"""Just Notes Kaggle / Cloud GPU Voice Cloning Server.

Runs OmniVoice on free Kaggle GPU (T4/P100) or any cloud GPU.
Provides an automated Cloudflare HTTPS tunnel and publishes its endpoint
to Just Notes so it connects with zero manual intervention.
"""

import os
import sys
import subprocess

# Ensure runtime dependencies are installed on Kaggle
for pkg in ["omnivoice", "fastapi", "uvicorn"]:
    try:
        __import__(pkg)
    except ImportError:
        print(f"--> Installing {pkg}...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

import base64
import hashlib
import io
import re
import tempfile
import time
import urllib.request
from collections import OrderedDict
from typing import Optional

import numpy as np
import scipy.io.wavfile
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from omnivoice import OmniVoice

CHANNEL = os.environ.get("JUSTNOTES_CHANNEL", "justnotes_voice_sahas")

app = FastAPI(title="Just Notes Voice Cloning Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"--> Loading OmniVoice (k2-fsa/OmniVoice) on {DEVICE} ({DTYPE})...")
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=DEVICE,
    dtype=DTYPE,
)
print(f"--> OmniVoice loaded successfully on {DEVICE}!")

MAX_PROMPT_CACHE = 32
MAX_REF_AUDIO_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 5000

prompt_cache: "OrderedDict[str, object]" = OrderedDict()


def _cache_set(key: str, val: object) -> None:
    prompt_cache[key] = val
    prompt_cache.move_to_end(key)
    while len(prompt_cache) > MAX_PROMPT_CACHE:
        prompt_cache.popitem(last=False)

LANG_MAP = {
    "ne": "npi",
    "mixed": "npi",
    "npi": "npi",
    "en": "en",
}


class CloneRequest(BaseModel):
    text: str
    language: str = "en"
    ref_audio_b64: Optional[str] = None
    ref_text: str = ""
    speaker_id: Optional[str] = None
    num_step: int = 16
    speed: float = 1.0


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Just Notes Voice Cloning Server",
        "model": "k2-fsa/OmniVoice",
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cached_speakers": list(prompt_cache.keys()),
        "default_num_step": 16,
    }


@app.post("/clone_voice")
def clone_voice(req: CloneRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="Text exceeds maximum length")

    speaker_key = req.speaker_id or "default"
    prompt = None

    if req.ref_audio_b64:
        try:
            ref_bytes = base64.b64decode(req.ref_audio_b64, validate=True)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {e}")
        if len(ref_bytes) > MAX_REF_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Reference audio exceeds maximum size")

        ref_hash = hashlib.sha256(ref_bytes).hexdigest()
        if ref_hash in prompt_cache:
            prompt = prompt_cache[ref_hash]
            prompt_cache.move_to_end(ref_hash)
            _cache_set(speaker_key, prompt)
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(ref_bytes)
                tmp_path = tmp.name

            try:
                prompt = model.create_voice_clone_prompt(
                    ref_audio=tmp_path,
                    ref_text=req.ref_text or "Reference voice audio sample",
                )
                _cache_set(ref_hash, prompt)
                _cache_set(speaker_key, prompt)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    elif speaker_key in prompt_cache:
        prompt = prompt_cache[speaker_key]
        prompt_cache.move_to_end(speaker_key)
    elif prompt_cache:
        # Fallback to the most recently used cached prompt
        prompt = next(reversed(prompt_cache.values()))
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Speaker '{speaker_key}' not enrolled yet. Please provide ref_audio_b64 on the first request.",
        )

    omni_lang = LANG_MAP.get(req.language, "en")

    torch.manual_seed(0)
    with torch.inference_mode():
        kwargs = {
            "text": text,
            "language": omni_lang,
            "voice_clone_prompt": prompt,
            "num_step": max(12, min(40, req.num_step)),
            "speed": max(0.5, min(2.0, req.speed)),
        }
        try:
            audio = model.generate(**kwargs)[0]
        except TypeError:
            audio = model.generate(text=text, language=omni_lang, voice_clone_prompt=prompt)[0]

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    if hasattr(audio, "cpu"):
        audio_np = audio.cpu().numpy()
    else:
        audio_np = np.array(audio)

    # Normalize float32 audio in [-1.0, 1.0] to 16-bit PCM WAV at 24 kHz
    audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, 24000, audio_int16)
    buf.seek(0)

    return Response(content=buf.read(), media_type="audio/wav")


def start_tunnel_and_server(port: int = 8000):
    """Start cloudflared tunnel to expose HTTPS URL, then run uvicorn."""
    cf_bin = "./cloudflared"
    if not os.path.exists(cf_bin):
        print("--> Downloading Cloudflare Tunnel binary...")
        subprocess.run(
            ["curl", "-sLo", "cloudflared", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
            check=True,
        )
        os.chmod("cloudflared", 0o755)

    print("--> Starting Cloudflare tunnel...")
    tunnel_proc = subprocess.Popen(
        ["./cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    public_url = None
    deadline = time.time() + 45
    while time.time() < deadline:
        line = tunnel_proc.stdout.readline()
        if not line:
            break
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if match:
            public_url = match.group(0)
            break

    if public_url:
        print("\n" + "=" * 64)
        print(f"🎉 YOUR JUST NOTES KAGGLE VOICE SERVER URL:")
        print(f"👉  {public_url}")
        print("=" * 64 + "\n")

        # Publish public URL to Just Notes sync channel
        try:
            req = urllib.request.Request(
                f"https://ntfy.sh/{CHANNEL}",
                data=public_url.encode("utf-8"),
                headers={"Title": "Just Notes Voice Server Online"},
            )
            urllib.request.urlopen(req, timeout=10)
            print(f"--> Published tunnel URL to Just Notes channel: {CHANNEL}")
        except Exception as e:
            print(f"Notice: could not publish endpoint to ntfy: {e}")
    else:
        print("Notice: Cloudflare tunnel URL not detected automatically.")

    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    start_tunnel_and_server()

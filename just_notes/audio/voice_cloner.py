"""Voice Cloning engine for Just Notes.

Supports two backends:
1. Remote Kaggle / Cloud GPU server (0 MB disk space on Mac, fast GPU inference).
2. Local OmniVoice engine (Apple Silicon MPS / CPU) if weights are downloaded.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from ..paths import app_data_dir, model_home
from .voice_profile import VoiceProfile, read_take_wav

MODEL_NAME = "omnivoice"
HF_REPO = "k2-fsa/OmniVoice"
APPROX_SIZE_GB = 3.3

DEFAULT_REF_TEXTS = {
    "en": "The quick brown fox jumps over the lazy dog, and I am testing my microphone.",
    "ne": "म सहस हुँ, यो मेरो आवाज हो र म Just Notes चलाउँदै छु।",
    "mixed": "Tomorrow's meeting is at ten, so please मलाई report पठाइदिनुहोस्।",
}


class SynthesisResult(tuple):
    """2-element tuple (audio, error) with optional stats dict."""

    def __new__(cls, audio, error, stats=None):
        return super().__new__(cls, (audio, error))

    def __init__(self, audio, error, stats=None):
        self.audio = audio
        self.error = error
        self.stats = stats or {}


def estimate_processing_time(text: str) -> float:
    """Estimate GPU synthesis time in seconds based on text length."""
    char_count = len((text or "").strip())
    # Tesla T4 GPU takes ~1.8s base roundtrip + ~0.018s per char
    return max(2.0, round(1.8 + char_count * 0.018, 1))


def split_text_into_sentences(text: str) -> list[str]:
    """Split text into natural spoken sentence chunks."""
    t = (text or "").strip()
    if not t:
        return []
    raw_parts = re.split(r"([।\.!\?]+|\n+)", t)
    sentences = []
    curr = ""
    for part in raw_parts:
        curr += part
        if re.search(r"[।\.!\?]+|\n+", part):
            s = curr.strip()
            if s:
                sentences.append(s)
            curr = ""
    if curr.strip():
        sentences.append(curr.strip())
    # Merge tiny fragments (< 25 chars) with preceding sentence if possible
    merged: list[str] = []
    for s in sentences:
        if merged and len(merged[-1]) < 25 and (len(merged[-1]) + len(s) < 140):
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    return merged or [t]


_REMOTE_ENROLLED_SPEAKERS: set[tuple[str, str]] = set()


def clear_enrolled_speakers_cache() -> None:
    _REMOTE_ENROLLED_SPEAKERS.clear()


def get_tts_cache_dir() -> Path:
    """Directory where synthesized audio is cached."""
    p = app_data_dir() / "tts_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def normalize_server_url(url: str) -> str:
    """Ensure URL has scheme, strip trailing slashes, and enforce HTTPS for non-loopback hosts."""
    url = (url or "").strip()
    if not url:
        return ""
    if "://" not in url:
        url = "https://" + url
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not parsed.netloc or not host or scheme not in ("http", "https"):
        raise ValueError("Invalid voice server URL")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ValueError("Remote voice server URL must use HTTPS")
    return url.rstrip("/")


def _decode_wav_bytes(wav_bytes: bytes) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Decode WAV bytes (1/2/3/4-byte PCM, mono or multi-channel) into float32 mono array."""
    import wave

    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        nchannels = w.getnchannels()
        sampwidth = w.getsampwidth()
        nframes = w.getnframes()
        raw_frames = w.readframes(nframes)

    if sampwidth == 1:
        audio = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
        audio = (np.pad(b, ((0, 0), (1, 0))).view("<i4").ravel() >> 8).astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw_frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None, f"Unsupported WAV sample width: {sampwidth} bytes"
    if nchannels > 1:
        audio = audio.reshape(-1, nchannels).mean(axis=1).astype(np.float32)
    return audio, None


def test_remote_server(server_url: str, timeout: float = 6.0) -> Tuple[bool, str]:
    """Test if the Kaggle / Cloud GPU OmniVoice server is online."""
    norm_url = normalize_server_url(server_url)
    if not norm_url:
        return False, "Server URL is empty"

    health_url = f"{norm_url}/health"
    try:
        req = urllib.request.Request(
            health_url,
            headers={"User-Agent": "JustNotes/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                try:
                    payload = json.loads(resp.read().decode("utf-8"))
                    device = payload.get("gpu_name") or payload.get("device") or payload.get("model") or "Ready"
                    cached = payload.get("cached_speakers") or []
                    for spk in cached:
                        if isinstance(spk, str):
                            _REMOTE_ENROLLED_SPEAKERS.add((norm_url, spk))
                    return True, f"Online ({device})"
                except Exception:
                    return True, "Online"
            return False, f"Server returned HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP Error {e.code}"
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", str(e))
        return False, f"Connection failed: {reason}"
    except Exception as e:
        return False, f"Error: {e}"


def generate_remote(
    server_url: str,
    text: str,
    lang: str = "en",
    profile: Optional[VoiceProfile] = None,
    timeout: float = 90.0,
    progress_cb: Optional[Callable[[int, Optional[int]], None]] = None,
    use_cache: bool = True,
    num_step: int = 16,
    speed: float = 1.0,
) -> SynthesisResult:
    """
    Send text and enrolled reference audio to the Kaggle / Cloud GPU server.
    Returns SynthesisResult(audio_float32, error_message, stats_dict).
    """
    try:
        norm_url = normalize_server_url(server_url)
    except ValueError as e:
        return SynthesisResult(None, str(e), {})
    if not norm_url:
        return SynthesisResult(None, "Kaggle server URL is not configured", {})

    profile = profile or VoiceProfile.load()
    if not profile or not profile.clips:
        return SynthesisResult(None, "Voice profile is not enrolled yet. Please enroll your voice first.", {})

    # Pick best reference take based on language
    ref_pid = "mixed"
    if lang == "ne":
        ref_pid = "ne" if "ne" in profile.clips else "mixed"
    elif lang == "en":
        ref_pid = "en" if "en" in profile.clips else "mixed"

    ref_path = profile.clip_path(ref_pid)
    if not ref_path or not ref_path.exists():
        # Fallback to any available clip
        for pid in ("mixed", "en", "ne"):
            p = profile.clip_path(pid)
            if p and p.exists():
                ref_path = p
                ref_pid = pid
                break

    if not ref_path or not ref_path.exists():
        return SynthesisResult(None, "Could not find reference voice take on this computer.", {})

    # Check local cache first for instant playback
    import hashlib
    clean_text = text.strip()
    cache_key = hashlib.sha256(f"{clean_text}|{lang}|{profile.updated}|{ref_pid}|{speed}".encode("utf-8")).hexdigest()[:16]
    cache_file = get_tts_cache_dir() / f"{cache_key}.wav"
    if use_cache and cache_file.exists():
        audio = read_take_wav(cache_file)
        if audio is not None and len(audio) > 0:
            dur = len(audio) / 24000.0
            return SynthesisResult(audio, None, {
                "cached": True,
                "bytes_downloaded": cache_file.stat().st_size,
                "elapsed_s": 0.01,
                "audio_duration_s": round(dur, 2),
                "speed_ratio": 99.0,
            })

    try:
        ref_wav_bytes = ref_path.read_bytes()
    except Exception as e:
        return SynthesisResult(None, f"Failed to read reference audio: {e}", {})

    ref_text = DEFAULT_REF_TEXTS.get(ref_pid, DEFAULT_REF_TEXTS["en"])
    speaker_key = f"{ref_pid}_{getattr(profile, 'updated', 'v1')}".replace(" ", "_").replace(":", "_")

    def _execute_req(include_ref_audio: bool):
        payload_data = {
            "text": text,
            "language": lang,
            "speaker_id": speaker_key,
            "num_step": num_step,
            "speed": speed,
        }
        if include_ref_audio:
            payload_data["ref_audio_b64"] = base64.b64encode(ref_wav_bytes).decode("ascii")
            payload_data["ref_text"] = ref_text

        post_data = json.dumps(payload_data).encode("utf-8")
        clone_url = f"{norm_url}/clone_voice"
        req = urllib.request.Request(
            clone_url,
            data=post_data,
            headers={
                "User-Agent": "JustNotes/1.0",
                "Content-Type": "application/json",
                "Accept": "audio/wav, application/json",
            },
        )

        import time
        start_time = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            total_size_header = resp.headers.get("Content-Length")
            total_size = int(total_size_header) if total_size_header and total_size_header.isdigit() else None

            chunks = []
            bytes_read = 0
            chunk_size = 16384
            while True:
                part = resp.read(chunk_size)
                if not part:
                    break
                chunks.append(part)
                bytes_read += len(part)
                if progress_cb:
                    progress_cb(bytes_read, total_size)

            raw_body = b"".join(chunks)
            elapsed = time.time() - start_time

            wav_bytes = None
            if "audio" in content_type or raw_body.startswith(b"RIFF"):
                wav_bytes = raw_body
            else:
                try:
                    resp_json = json.loads(raw_body.decode("utf-8"))
                    if "audio_b64" in resp_json:
                        wav_bytes = base64.b64decode(resp_json["audio_b64"])
                except Exception:
                    pass

            if not wav_bytes:
                return None, "Server did not return valid audio data", {}

            audio, wav_err = _decode_wav_bytes(wav_bytes)
            if wav_err:
                return None, wav_err, {}

            dur = len(audio) / 24000.0 if audio is not None else 0.0
            ratio = (dur / elapsed) if elapsed > 0 else 1.0

            # Save to local cache
            if use_cache and audio is not None and len(audio) > 0:
                try:
                    from .voice_profile import write_take_wav
                    write_take_wav(cache_file, audio, sr=24000)
                except Exception:
                    pass

            stats = {
                "cached": False,
                "bytes_downloaded": bytes_read,
                "elapsed_s": round(elapsed, 2),
                "audio_duration_s": round(dur, 2),
                "speed_ratio": round(ratio, 2),
            }
            return audio, None, stats

    is_enrolled = (norm_url, speaker_key) in _REMOTE_ENROLLED_SPEAKERS
    try:
        audio, err, stats = _execute_req(include_ref_audio=not is_enrolled)
        if audio is not None:
            _REMOTE_ENROLLED_SPEAKERS.add((norm_url, speaker_key))
            return SynthesisResult(audio, None, stats)
        return SynthesisResult(None, err or "Synthesis failed", {})
    except urllib.error.HTTPError as e:
        if is_enrolled and e.code in (400, 422):
            _REMOTE_ENROLLED_SPEAKERS.discard((norm_url, speaker_key))
            try:
                audio, err, stats = _execute_req(include_ref_audio=True)
                if audio is not None:
                    _REMOTE_ENROLLED_SPEAKERS.add((norm_url, speaker_key))
                    return SynthesisResult(audio, None, stats)
            except Exception:
                pass
        try:
            err_body = e.read().decode("utf-8", errors="replace")
            err_json = json.loads(err_body)
            detail = err_json.get("detail", err_body)
        except Exception:
            detail = str(e)
        return SynthesisResult(None, f"Kaggle server error ({e.code}): {detail}", {})
    except urllib.error.URLError as e:
        return SynthesisResult(None, f"Network error connecting to Kaggle: {getattr(e, 'reason', str(e))}", {})
    except Exception as e:
        return SynthesisResult(None, f"Synthesis error: {e}", {})


# ── Local On-Device Fallback (if weights exist) ───────────────────────────────

def get_omnivoice_dir() -> Path:
    """Folder where the OmniVoice weights are stored on this Mac."""
    for base in [model_home(MODEL_NAME), app_data_dir() / "models"]:
        p = base / MODEL_NAME
        if p.exists() and (p / "model.safetensors").exists():
            return p
    return app_data_dir() / "models" / MODEL_NAME


def is_omnivoice_downloaded() -> bool:
    """True if model weights are present on disk."""
    p = get_omnivoice_dir()
    return (
        p.exists()
        and (p / "model.safetensors").exists()
        and (p / "config.json").exists()
    )


def is_omnivoice_runtime_available() -> bool:
    """True if PyTorch and OmniVoice are importable."""
    try:
        import torch  # noqa: F401
        import omnivoice  # noqa: F401
        return True
    except ImportError:
        return False


def is_cloner_available() -> bool:
    """True if local model weights and runtime dependencies are ready."""
    return is_omnivoice_downloaded() and is_omnivoice_runtime_available()


class VoiceCloner:
    """Local runner for zero-shot voice cloning (when downloaded on Mac)."""

    _instance: Optional["VoiceCloner"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._model = None
        self._loaded_device = None

    @classmethod
    def get(cls) -> "VoiceCloner":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def is_ready(self) -> bool:
        return is_cloner_available()

    def generate(
        self,
        text: str,
        lang: str = "en",
        profile: Optional[VoiceProfile] = None,
        seed: int = 0,
    ) -> Optional[np.ndarray]:
        if not self.is_ready():
            return None

        profile = profile or VoiceProfile.load()
        if not profile:
            return None

        ref_pid = "mixed"
        if lang == "ne":
            ref_pid = "ne" if "ne" in profile.clips else "mixed"
        elif lang == "en":
            ref_pid = "en" if "en" in profile.clips else "mixed"

        ref_path = profile.clip_path(ref_pid)
        if not ref_path or not ref_path.exists():
            return None

        ref_text = DEFAULT_REF_TEXTS.get(ref_pid, DEFAULT_REF_TEXTS["en"])

        try:
            import torch
            from omnivoice import OmniVoice

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            model_dir = str(get_omnivoice_dir())

            if self._model is None or self._loaded_device != device:
                self._model = OmniVoice.from_pretrained(
                    model_dir,
                    device_map=device,
                    dtype=torch.float16 if device == "mps" else torch.float32,
                )
                self._loaded_device = device

            prompt = self._model.create_voice_clone_prompt(
                ref_audio=str(ref_path),
                ref_text=ref_text,
            )

            lang_map = {"ne": "npi", "en": "en", "mixed": "npi"}
            omni_lang = lang_map.get(lang, "en")

            torch.manual_seed(seed)
            audio = self._model.generate(
                text=text,
                language=omni_lang,
                voice_clone_prompt=prompt,
            )[0]

            if device == "mps":
                torch.mps.synchronize()

            if hasattr(audio, "cpu"):
                audio = audio.cpu().numpy()

            return audio.astype(np.float32)

        except Exception as e:
            print(f"[VoiceCloner] Local generation error: {e}", file=sys.stderr)
            return None

"""Turn a scripted meeting (lab/simulate/meetings/*.json) into a 16 kHz WAV with known speakers and timings.

Each turn is voiced with Microsoft's neural voices (edge-tts; only the scripted text is sent), then the turns
are joined with short natural pauses. Two versions per meeting:
  clean  the voices as they come
  room   background noise (about 20 dB below speech) and a little echo, like a laptop mic in a meeting room

  uv run --with edge-tts python lab/simulate/make_audio.py [meeting ids...] [--out DIR]

Writes <out>/<id>/<variant>.wav and <out>/<id>/truth.json (speaker, start, end, text, lang per turn).
Voiced turns are cached in <out>/_tts so re-runs don't fetch again.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000
DEFAULT_OUT = Path.home() / "Documents" / "JustNotes-lab" / "sim"


def turn_lang(text: str, meeting_lang: str) -> str:
    has_dev = bool(re.search(r"[\u0900-\u097F]", text))
    has_lat = bool(re.search(r"[A-Za-z]", text))
    if has_dev and has_lat:
        return "mixed"
    return "ne" if has_dev else "en"


async def _tts(text: str, voice: str, path: Path) -> None:
    import edge_tts

    for attempt in range(4):
        try:
            await edge_tts.Communicate(text, voice).save(str(path))
            return
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(2 * (attempt + 1))


def decode_16k_mono(path: Path) -> np.ndarray:
    import av

    out = []
    with av.open(str(path)) as f:
        res = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for frame in f.decode(audio=0):
            for r in res.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
        for r in res.resample(None):
            out.append(r.to_ndarray().reshape(-1))
    audio = np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
    # trim the voice engine's own leading/trailing silence so our pauses are the real ones
    idx = np.where(np.abs(audio) > 0.01)[0]
    return audio[max(0, idx[0] - 800): idx[-1] + 800] if len(idx) else audio


def room(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # short echo: exponentially decaying noise impulse (~180 ms), mixed in at a low level
    n = int(0.18 * SR)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-np.linspace(0, 6, n)).astype(np.float32)
    ir[0] = 1.0
    ir /= np.sqrt(np.sum(ir ** 2))
    from scipy.signal import fftconvolve

    wet = fftconvolve(audio, ir)[: len(audio)].astype(np.float32)
    mixed = 0.75 * audio + 0.25 * wet
    # pinkish background noise ~20 dB below the speech level
    white = rng.standard_normal(len(mixed)).astype(np.float32)
    pink = np.cumsum(white) * 0.02
    pink -= np.convolve(pink, np.ones(400) / 400, mode="same")
    noise = 0.6 * pink + 0.4 * white
    speech_rms = np.sqrt(np.mean(mixed[np.abs(mixed) > 0.01] ** 2)) if np.any(np.abs(mixed) > 0.01) else 0.05
    noise *= (speech_rms / 10.0) / (np.sqrt(np.mean(noise ** 2)) + 1e-9)
    return (mixed + noise).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


async def build(meeting_path: Path, out: Path) -> Path:
    m = json.loads(meeting_path.read_text(encoding="utf-8"))
    cache = out / "_tts"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    pieces, truth, t = [], [], 0.6
    lead = np.zeros(int(0.6 * SR), np.float32)
    pieces.append(lead)
    for turn in m["turns"]:
        voice = m["speakers"][turn["speaker"]]["voice"]
        key = hashlib.sha1(f"{voice}|{turn['text']}".encode()).hexdigest()[:16]
        mp3 = cache / f"{key}.mp3"
        if not mp3.exists():
            await _tts(turn["text"], voice, mp3)
        audio = decode_16k_mono(mp3)
        audio *= 10 ** (rng.uniform(-3, 1.5) / 20)  # people sit at different distances from the mic
        dur = len(audio) / SR
        truth.append({"speaker": turn["speaker"], "start": round(t, 3), "end": round(t + dur, 3),
                      "text": turn["text"], "lang": turn_lang(turn["text"], m["language"])})
        gap = float(turn.get("gap", rng.uniform(0.35, 0.9)))
        pieces += [audio, np.zeros(int(gap * SR), np.float32)]
        t += dur + gap
    clean = np.concatenate(pieces)
    peak = float(np.max(np.abs(clean))) or 1.0
    clean = (clean * (0.7 / peak)).astype(np.float32)
    d = out / m["id"]
    d.mkdir(parents=True, exist_ok=True)
    write_wav(d / "clean.wav", clean)
    write_wav(d / "room.wav", np.clip(room(clean, rng), -1, 1))
    (d / "truth.json").write_text(json.dumps({"id": m["id"], "title": m["title"], "language": m["language"],
                                              "speakers": list(m["speakers"]), "turns": truth,
                                              "expected": m.get("expected", {})}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    print(f"{m['id']}: {len(truth)} turns, {len(clean) / SR:.1f} s -> {d}")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    files = sorted((HERE / "meetings").glob("*.json"))
    if a.ids:
        files = [f for f in files if f.stem in a.ids]
    for f in files:
        asyncio.run(build(f, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

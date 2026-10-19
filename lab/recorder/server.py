"""Record voice clips for text-to-speech: http://127.0.0.1:8766 (reachable from this Mac only).

    PYTHONPATH=. .venv/bin/python lab/recorder/server.py [sentences.jsonl]

Takes are saved at the microphone's own rate (48 kHz on a Mac) as 24-bit WAV, never resampled,
in ~/Documents/JustNotes-lab/voice/<list name>/ (or $JUSTNOTES_LAB/voice/...). Each take is checked right away: level, room
noise, an ending cut off, and whether Kriti (Nepali, mixed) or Whisper (English) heard the
sentence as written. A good take is kept on its own; anything else waits for a decision.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import sys
import threading
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from just_notes.paths import model_home
from just_notes.text.scoring import MISSED, score_take

HERE = Path(__file__).parent
PORT = 8766
SENTENCES = OUT = TAKES = LOG = Path()


def configure(sentences_file: Path) -> None:
    """Which reading list to record, and where its takes go."""
    global SENTENCES, OUT, TAKES, LOG
    SENTENCES = Path(sentences_file)
    lab = Path(os.environ.get("JUSTNOTES_LAB") or Path.home() / "Documents" / "JustNotes-lab")
    OUT = lab / "voice" / SENTENCES.stem.replace("sentences_", "")
    TAKES, LOG = OUT / "takes", OUT / "takes.jsonl"

# What a usable take looks like. Speech sits ~20 dB under full scale; a quiet room is -60 dBFS or lower.
NOISY_ROOM_DB = -50.0
QUIET_SPEECH_DB = -35.0
LOUD_PEAK_DB = -1.0
MIN_ACCURACY = 0.85
# A finished take ends at room level (the page records 0.6 s past Space); cut-off old takes ended
# 3 to 8 dB under speech and 14 to 26 dB above the room.
CUT_UNDER_SPEECH_DB = 15.0
CUT_ABOVE_ROOM_DB = 12.0

_engines: dict = {}
_lock = threading.Lock()


def load_engines() -> None:
    """Kriti for Nepali and mixed takes, Whisper for English ones (from Just Talk's models, read only)."""
    from just_notes.stt.kriti_engine import KritiEngine

    kriti = KritiEngine(model_home("kriti-onnx-v1"))
    kriti.transcribe(np.zeros(16000, np.float32), language="ne")  # warm up
    _engines["kriti"] = kriti
    try:
        from faster_whisper import WhisperModel

        _engines["whisper"] = WhisperModel(str(model_home("large-v3-turbo") / "large-v3-turbo"), device="cpu", compute_type="int8")
    except Exception as e:  # English takes are then checked for level and noise only
        print(f"[Recorder] Whisper unavailable: {e}", file=sys.stderr)
    print("[Recorder] Checkers ready", flush=True)


def heard(audio: np.ndarray, sr: int, lang: str) -> str:
    g = gcd(16000, sr)
    a16 = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    if lang == "en":
        if "whisper" not in _engines:
            return ""
        segments, _ = _engines["whisper"].transcribe(a16, language="en", beam_size=5, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments)
    return _engines["kriti"].transcribe(a16, language="ne") if "kriti" in _engines else ""


def frame_db(audio: np.ndarray, sr: int) -> np.ndarray:
    n = int(0.02 * sr)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)


def room(audio: np.ndarray, sr: int) -> dict:
    db = frame_db(audio, sr)
    noise = float(np.percentile(db, 50))
    verdict = "quiet" if noise <= -60 else "ok" if noise <= NOISY_ROOM_DB else "noisy"
    return {"noise_db": round(noise, 1), "sr": sr, "verdict": verdict}


def check(audio: np.ndarray, sr: int, sentence: dict) -> dict:
    db = frame_db(audio, sr)
    noise, speech = float(np.percentile(db, 10)), float(np.percentile(db, 95))
    peak = float(20 * np.log10(np.abs(audio).max() + 1e-9))
    # Still speaking when it stopped: the last 100 ms is near speech level and well above the room.
    # The page records 0.3 s before Space is pressed, so the start is room noise even in a long take
    # where too little of it is silent for the percentile alone.
    room_db = min(noise, float(np.median(db[:10])))
    last = float(db[-5:].max())
    cut = last > speech - CUT_UNDER_SPEECH_DB and last > room_db + CUT_ABOVE_ROOM_DB
    problems = []
    if peak > LOUD_PEAK_DB:
        problems.append("Too loud: move back a little.")
    if speech < QUIET_SPEECH_DB:
        problems.append("Too quiet: move a little closer.")
    if noise > NOISY_ROOM_DB:
        problems.append(f"Noisy background ({noise:.0f} dBFS).")
    if cut:
        problems.append("It stopped while you were still speaking.")
    with _lock:
        text = heard(audio, sr, sentence["lang"])
    words, accuracy, extra = [], None, 0
    if text:
        score = score_take(sentence["text"], text, "en" if sentence["lang"] == "en" else "ne")
        accuracy, extra = round(score.accuracy, 3), score.inserted
        words = [{"text": w.text, "status": w.status, "heard": w.heard} for w in score.words]
        missed = [w.text for w in score.words if w.status == MISSED]
        if accuracy < MIN_ACCURACY or extra >= 2 or missed:
            problems.append("What was heard doesn't match the sentence. Listen back: was it you or the checker?")
    return {"secs": round(len(audio) / sr, 2), "sr": sr, "peak_db": round(peak, 1), "noise_db": round(noise, 1),
            "speech_db": round(speech, 1), "snr_db": round(speech - noise, 1), "heard": text, "accuracy": accuracy,
            "extra_words": extra, "words": words, "problems": problems, "good": not problems}


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """24-bit PCM, mono, at the rate it was recorded."""
    ints = (np.clip(audio, -1.0, 1.0 - 2 ** -23) * 2 ** 23).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(sr)
        w.writeframes(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


def sentences() -> list:
    return [json.loads(line) for line in SENTENCES.read_text(encoding="utf-8").splitlines() if line.strip()]


def events() -> list:
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip()]


def log(event: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({**event, "t": int(time.time())}, ensure_ascii=False) + "\n")


def state() -> dict:
    kept, skipped, last, room_check, takes = {}, set(), None, None, {}
    for e in events():
        kind = e["event"]
        if kind == "take":
            takes[e["file"]] = e
        elif kind == "keep":
            kept[e["id"]] = e["file"]; skipped.discard(e["id"]); last = e["id"]
        elif kind == "skip":
            skipped.add(e["id"]); kept.pop(e["id"], None); last = e["id"]
        elif kind == "unkeep":
            kept.pop(e["id"], None); skipped.discard(e["id"])
        elif kind == "room":
            room_check = e
    rows = sentences()
    left = [r for r in rows if r["id"] not in kept and r["id"] not in skipped]
    by = {}
    for r in rows:
        if r["id"] in kept:
            k = f"{r['lang']} {r['set']}"
            by[k] = round(by.get(k, 0) + takes.get(kept[r["id"]], {}).get("secs", 0) / 60, 1)
    return {"total": len(rows), "done": len(rows) - len(left), "skipped": len(skipped), "next": left[0] if left else None,
            "last": last, "minutes": by, "room": room_check, "ready": "kriti" in _engines,
            "out": str(OUT)}


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/state"):
            return self._send(state())
        if m := re.fullmatch(r"/take/([\w.-]+\.wav)", self.path):
            path = TAKES / m[1]
            return self._send(path.read_bytes(), "audio/wav") if path.exists() else self._send({}, code=404)
        return self._send((HERE / "record.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        from urllib.parse import parse_qs, urlparse

        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        rows = {r["id"]: r for r in sentences()}
        if url.path == "/api/room":
            result = room(np.frombuffer(body, "<f4"), int(q["sr"]))
            log({"event": "room", **result, "device": q.get("device", "")})
            return self._send(result)
        sentence = rows.get(q.get("id", ""))
        if sentence is None:
            return self._send({"error": "unknown sentence"}, code=400)
        if url.path == "/api/take":
            audio, sr = np.frombuffer(body, "<f4").astype(np.float32), int(q["sr"])
            TAKES.mkdir(parents=True, exist_ok=True)
            n = sum(1 for _ in TAKES.glob(f"{sentence['id']}_*.wav")) + 1
            name = f"{sentence['id']}_{n}.wav"
            save_wav(TAKES / name, audio, sr)
            result = check(audio, sr, sentence)
            log({"event": "take", "id": sentence["id"], "file": name, **{k: v for k, v in result.items() if k != "words"}})
            if result["good"]:
                log({"event": "keep", "id": sentence["id"], "file": name})
            return self._send({**result, "file": name, "state": state()})
        if url.path == "/api/keep":
            log({"event": "keep", "id": sentence["id"], "file": q["file"]})
        elif url.path == "/api/skip":
            log({"event": "skip", "id": sentence["id"]})
        elif url.path == "/api/unkeep":
            log({"event": "unkeep", "id": sentence["id"]})
        else:
            return self._send({"error": "unknown"}, code=404)
        return self._send(state())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    configure(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sentences_step1.jsonl")
    threading.Thread(target=load_engines, daemon=True).start()
    print(f"Recorder: http://127.0.0.1:{PORT}  (takes go to {OUT})", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

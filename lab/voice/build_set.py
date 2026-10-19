"""Turn a reading list's kept takes into a voice dataset: trimmed, rumble removed, levels matched.

    PYTHONPATH=. .venv/bin/python lab/voice/build_set.py [step1]

Reads ~/Documents/JustNotes-lab/voice/<list>/takes.jsonl and writes <list>/dataset/:
- wavs/<id>.wav: 48 kHz (the recorded rate) 24-bit mono, from 0.15 s before the first word to
  0.25 s after the last, a 60 Hz high-pass for the rumble, speech level set to -23 dBFS RMS
  (peaks kept under -1 dBFS)
- metadata.jsonl: id, lang, set, text (what was said: the review's answer, else the sentence),
  written (the sentence as shown), take, secs, noise_db, start/end in the take, pause_cut_s,
  false_start_s

Pauses longer than 0.6 s inside a sentence (reading ahead, mostly in Nepali) become 0.4 s: a voice
model trained on them would stop mid-sentence at random. The words are untouched.
A false start ("तिमीले पठाउनु ... तपाईंले पठाउनुभएको ...") is dropped when the recognizer hears the
whole sentence in what follows a long pause.

The record page catches 0.3 s before Space and 0.6 s after: the Space key's click sits in those
margins. A burst shorter than 0.15 s, more than 0.3 s from any word, is a click or a knock, not speech.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from just_notes.text.scoring import score_take
from lab.recorder import server as recorder

FRAME = 0.01
LEAD, TAIL = 0.15, 0.25
MIN_SPEECH = 0.06  # shorter bursts are never words
WORD = 0.15  # a burst this long is a word; shorter ones count only next to one (0.3 s or closer)
NEAR = 0.3
LONG_PAUSE, PAUSE = 0.6, 0.4
PRE_ROLL = 0.45  # the page keeps 0.3 s from before Space; the key's own sound follows
WHOLE_SENTENCE = 0.9  # what is kept after a dropped start must still be heard as the sentence
TARGET_RMS_DB, PEAK_DB = -23.0, -1.0


def load_wav(path: Path) -> tuple:
    with wave.open(str(path)) as w:
        sr, n, width = w.getframerate(), w.getnframes(), w.getsampwidth()
        raw = w.readframes(n)
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        return (np.pad(b, ((0, 0), (1, 0))).view("<i4").ravel() >> 8) / 2 ** 23, sr
    return np.frombuffer(raw, "<i2") / 2 ** 15, sr


def frames_db(audio: np.ndarray, sr: int) -> np.ndarray:
    n = int(FRAME * sr)
    f = audio[: len(audio) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def speech_runs(db: np.ndarray) -> list:
    """(first, last) frame of each stretch louder than the room, at least MIN_SPEECH long."""
    floor, loud = np.percentile(db, 10), np.percentile(db, 95)
    on = db > max(floor + 12, loud - 35)
    runs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    keep = int(round(MIN_SPEECH / FRAME))
    return [r for r in runs if r[1] - r[0] + 1 >= keep]


def voice_runs(db: np.ndarray) -> list:
    runs = speech_runs(db)
    words = [r for r in runs if (r[1] - r[0] + 1) * FRAME >= WORD]
    near = int(NEAR / FRAME)
    return [r for r in runs if any(w[0] - near <= r[1] and r[0] <= w[1] + near for w in words)]


def phrases(audio: np.ndarray, sr: int) -> list:
    """Frame ranges of speech, split where the speaker paused longer than LONG_PAUSE. Sound that ends
    before Space was pressed is not part of the reading."""
    db = frames_db(sosfiltfilt(butter(2, 60, "highpass", fs=sr, output="sos"), audio), sr)
    runs = [r for r in voice_runs(db) if (r[1] + 1) * FRAME > PRE_ROLL]
    out = []
    for a, b in runs:
        if out and (a - out[-1][1]) * FRAME <= LONG_PAUSE:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [tuple(p) for p in out], db


def cut_points(audio: np.ndarray, sr: int, first: int = 0) -> list:
    """Sample ranges to keep, from phrase `first` on: each phrase with 0.15 s before and 0.25 s after,
    so a long pause between two phrases becomes 0.4 s."""
    found, db = phrases(audio, sr)
    if not found:
        return [(0, len(audio))]
    found = found[first:]
    lead, tail = int(LEAD / FRAME), int(TAIL / FRAME)
    floor = np.percentile(db, 10)
    ranges = []
    for i, (a, b) in enumerate(found):
        start, end = max(0, a - lead), min(len(db), b + 1 + tail)
        if i == 0:  # a click in the lead: start after it
            for k in range(a - 1, start - 1, -1):
                if db[k] > floor + 20:
                    start = k + 2
                    break
        if i == len(found) - 1:  # a click in the tail: end before it
            for k in range(b + 1, end):
                if db[k] > floor + 20:
                    end = k - 1
                    break
        ranges.append((start, end))
    n = int(FRAME * sr)
    return [(a * n, min(len(audio), b * n)) for a, b in ranges]


def joined(audio: np.ndarray, sr: int, ranges: list) -> np.ndarray:
    """The kept ranges back to back, with a 10 ms crossfade at each join."""
    fade = int(0.01 * sr)
    out = audio[ranges[0][0]:ranges[0][1]].copy()
    for a, b in ranges[1:]:
        piece = audio[a:b]
        ramp = np.linspace(0, 1, fade)
        out[-fade:] = out[-fade:] * (1 - ramp) + piece[:fade] * ramp
        out = np.concatenate([out, piece[fade:]])
    return out


def drop_false_start(audio: np.ndarray, sr: int, row: dict, text: str) -> int:
    """Index of the first phrase to keep (needs the recognizers loaded). Dropping phrases must make the
    sentence heard better (the false start's extra words are gone; a missed real word would score the
    same), and what is left must still be heard as the whole sentence."""
    found, _ = phrases(audio, sr)
    if len(found) < 2 or "kriti" not in recorder._engines:
        return 0
    lang = "en" if row["lang"] == "en" else "ne"

    def score(first: int) -> float:
        clip = joined(audio, sr, cut_points(audio, sr, first)).astype(np.float32)
        s = score_take(text, recorder.heard(clip, sr, row["lang"]), lang)
        return s.accuracy if not s.inserted else s.accuracy - 0.01 * s.inserted

    whole = score(0)
    best = 0
    for first in range(1, len(found)):
        rest = score(first)
        if rest >= WHOLE_SENTENCE and rest > whole:
            best = first
    return best


def finish(audio: np.ndarray, sr: int) -> np.ndarray:
    clean = sosfiltfilt(butter(2, 60, "highpass", fs=sr, output="sos"), audio)
    db = frames_db(clean, sr)
    voiced = db[db > np.percentile(db, 95) - 30]
    rms_db = 10 * np.log10(np.mean(10 ** (voiced / 10)) + 1e-12)
    gain = 10 ** ((TARGET_RMS_DB - rms_db) / 20)
    peak = np.abs(clean).max() * gain
    if peak > 10 ** (PEAK_DB / 20):
        gain *= 10 ** (PEAK_DB / 20) / peak
    out = clean * gain
    fade = int(0.01 * sr)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out.astype(np.float32)


def build(list_name: str) -> dict:
    recorder.configure(recorder.HERE / f"sentences_{list_name}.jsonl")
    state = recorder.folded()
    rows = {r["id"]: r for r in recorder.sentences()}
    out = recorder.OUT / "dataset"
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    meta, minutes = [], {}
    for sid, file in state["kept"].items():
        row, take = rows[sid], state["takes"][file]
        audio, sr = load_wav(recorder.TAKES / file)
        said = state["said"].get(file, row["text"])
        first = drop_false_start(audio, sr, row, said)
        ranges = cut_points(audio, sr, first)
        clip = finish(joined(audio, sr, ranges), sr)
        recorder.save_wav(out / "wavs" / f"{sid}.wav", clip, sr)
        secs = round(len(clip) / sr, 2)
        a, b = ranges[0][0], ranges[-1][1]
        dropped = round(a / sr - cut_points(audio, sr)[0][0] / sr, 2) if first else 0.0
        meta.append({"id": sid, "lang": row["lang"], "set": row["set"], "text": said, "written": row["text"],
                     "take": file, "secs": secs, "noise_db": take.get("noise_db"), "start": round(a / sr, 2), "end": round(b / sr, 2),
                     "pause_cut_s": round((b - a) / sr - secs, 2), "false_start_s": dropped})
        key = f"{row['lang']} {row['set']}"
        minutes[key] = minutes.get(key, 0) + secs / 60
    order = {r: i for i, r in enumerate(rows)}
    meta.sort(key=lambda m: order[m["id"]])
    (out / "metadata.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta), encoding="utf-8")
    return {"clips": len(meta), "minutes": {k: round(v, 1) for k, v in sorted(minutes.items())},
            "total_minutes": round(sum(minutes.values()), 1), "out": str(out)}


if __name__ == "__main__":
    recorder.load_engines()
    print(json.dumps(build(sys.argv[1] if len(sys.argv) > 1 else "step1"), ensure_ascii=False, indent=1))

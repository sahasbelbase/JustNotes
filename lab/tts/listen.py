"""Blind listening test for the voice comparison, served by the lab dashboard at /listen.

Each sentence comes in four versions in a shuffled order, labelled A to D: Sahas's own recording
(a hidden check: if it doesn't come out on top, the ratings aren't telling us much) and three
models. Every clip is played at the same loudness and the same sample rate (22.05 kHz, the lowest of
the models), so neither a louder clip nor his 48 kHz recording's extra crispness gives anything away.
Names stay hidden until every clip is rated. Ratings go to ~/Documents/JustNotes-lab/tts/bakeoff/listening-<round>.jsonl.

Rounds "dad" and "sister" ("clone anyone", lab/tts/clone_people.py) have three versions, A to C: the
person's own recording and two clones made from their six enrollment sentences. The person rates their own voice.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import time
import wave
from pathlib import Path

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from lab.jobs import lab_dir
from lab.voice.build_set import frames_db, load_wav

# Round "ft1": the fine-tuned OmniVoice (best validation step 150, and the last step 600, which had
# overfit by validation loss) against zero-shot OmniVoice. Round 1, the zero-shot bake-off with
# chatterbox_v3 and piper_chitwan, is in listening.jsonl.
ITEMS = ["test-ne-01", "test-ne-03", "test-ne-05", "test-ne-08", "test-ne-10", "test-ne-13",
         "test-en-01", "test-en-04", "test-en-08", "test-mx-02", "test-mx-03", "test-mx-04"]
PEOPLE_SYSTEMS = ("real", "omnivoice", "omnivoice_ft_step150")
ROUNDS = {"ft1": {"systems": ("real", "omnivoice", "omnivoice_ft_step150", "omnivoice_ft_step600"), "person": None},
          "dad": {"systems": PEOPLE_SYSTEMS, "person": "dad"},
          "sister": {"systems": PEOPLE_SYSTEMS, "person": "sister"}}
DEFAULT_ROUND = "ft1"
TARGET_DB = -23.0
RATE = 22050


def base() -> Path:
    return lab_dir() / "tts" / "bakeoff"


def letters(rnd: str) -> str:
    return "ABCD"[:len(ROUNDS[rnd]["systems"])]


def ratings_file(rnd: str) -> Path:
    return base() / f"listening-{rnd}.jsonl"


def dataset(rnd: str) -> Path:
    return lab_dir() / "voice" / (ROUNDS[rnd]["person"] or "step1") / "dataset"


def sentences(rnd: str) -> dict:
    meta = dataset(rnd) / "metadata.jsonl"
    return {m["id"]: m for m in (json.loads(x) for x in meta.read_text(encoding="utf-8").splitlines() if x.strip())}


def order(rnd: str, item: str) -> list:
    """The systems behind the letters for one sentence: shuffled, but the same every time the page loads."""
    systems = list(ROUNDS[rnd]["systems"])
    random.Random(int(hashlib.sha1(f"{rnd}:{item}".encode()).hexdigest(), 16)).shuffle(systems)  # new letters each round
    return systems


def clip_path(rnd: str, item: str, system: str) -> Path:
    if system == "real":
        return dataset(rnd) / "wavs" / f"{item}.wav"
    person = ROUNDS[rnd]["person"]
    root = lab_dir() / "tts" / "people" / person if person else base()
    return next((root / system).rglob(f"{item}.wav"))


def clip_bytes(rnd: str, item: str, letter: str) -> bytes:
    """The clip as 16-bit WAV at RATE, with speech at the same loudness as every other clip."""
    system = order(rnd, item)[letters(rnd).index(letter)]
    audio, sr = load_wav(clip_path(rnd, item, system))
    if sr != RATE:
        g = gcd(RATE, sr)
        audio, sr = resample_poly(audio, RATE // g, sr // g), RATE
    db = frames_db(audio, sr)
    voiced = db[db > db.max() - 30]
    level = 10 * np.log10(np.mean(10 ** (voiced / 10)) + 1e-12)
    audio = audio * 10 ** ((TARGET_DB - level) / 20)
    peak = np.abs(audio).max()
    if peak > 0.89:
        audio = audio * 0.89 / peak
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1 - 2 ** -15) * 2 ** 15).astype("<i2").tobytes())
    return out.getvalue()


def ratings(rnd: str) -> dict:
    """Latest rating per (item, letter)."""
    out = {}
    if ratings_file(rnd).exists():
        for line in ratings_file(rnd).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["item"], r["letter"])] = r
    return out


def rate(rnd: str, item: str, letter: str, like: int, clear: int, wrong_words: bool) -> None:
    if item not in ITEMS or not letter or letter not in letters(rnd) or not (1 <= like <= 5 and 1 <= clear <= 5):
        raise ValueError("bad rating")
    ratings_file(rnd).parent.mkdir(parents=True, exist_ok=True)
    with open(ratings_file(rnd), "a", encoding="utf-8") as f:
        f.write(json.dumps({"item": item, "letter": letter, "system": order(rnd, item)[letters(rnd).index(letter)], "like": like,
                            "clear": clear, "wrong_words": bool(wrong_words), "t": int(time.time())}) + "\n")


def state(rnd: str) -> dict:
    """What the page shows. Which system is which only once everything is rated."""
    rows, done, abc = sentences(rnd), ratings(rnd), letters(rnd)
    items = []
    for item in ITEMS:
        given = {letter: {k: done[(item, letter)][k] for k in ("like", "clear", "wrong_words")}
                 for letter in abc if (item, letter) in done}
        items.append({"id": item, "lang": rows[item]["lang"], "text": rows[item].get("written", rows[item]["text"]),
                      "ratings": given})
    finished = all(len(i["ratings"]) == len(abc) for i in items)
    out = {"round": rnd, "person": ROUNDS[rnd]["person"], "letters": abc, "items": items, "finished": finished}
    if finished:
        by = {s: {"like": [], "clear": [], "wrong_words": 0, "best_like": 0} for s in ROUNDS[rnd]["systems"]}
        for item in ITEMS:
            names = order(rnd, item)
            for letter, system in zip(abc, names):
                r = done[(item, letter)]
                by[system]["like"].append(r["like"])
                by[system]["clear"].append(r["clear"])
                by[system]["wrong_words"] += r["wrong_words"]
            top = max(done[(item, letter)]["like"] for letter in abc)
            for letter, system in zip(abc, names):
                by[system]["best_like"] += done[(item, letter)]["like"] == top
            out_item = next(i for i in items if i["id"] == item)
            out_item["names"] = dict(zip(abc, names))
        out["results"] = {s: {"like": round(float(np.mean(v["like"])), 2), "clear": round(float(np.mean(v["clear"])), 2),
                              "wrong_words": v["wrong_words"], "rated_most_like_you": v["best_like"], "sentences": len(ITEMS)}
                          for s, v in by.items()}
    return out

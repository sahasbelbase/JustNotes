"""Score voice clips the same way for every text-to-speech candidate.

    PYTHONPATH=. .venv/bin/python lab/tts/score.py <folder of <id>.wav> [more folders...]

For each clip of a held-out sentence:
- understood: Kriti (Nepali, mixed) or Whisper (English) writes down what it hears.
  Nepali: character error rate against the sentence. English: word error rate against the sentence.
  Mixed: character error rate against what Kriti heard from Sahas's own take of that sentence,
  because Kriti writes the English words in Devanagari and the sentence has them in Latin letters.
- sounds like Sahas: CAM++ cosine similarity to his voice profile, the average of his training
  clips (held-out clips are never in the profile).
- length: clip seconds divided by his own take's seconds.
His own held-out takes go through the same scoring as "real", the best a model could do.
Writes <folder>/scores.json and prints a summary per language.
"""

from __future__ import annotations

import json
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from just_notes.audio.speaker_recognizer import SpeakerRecognizer
from just_notes.text.scoring import _PUNCT, devanagari_key, english_key
from lab.recorder import server as recorder
from lab.voice.build_set import load_wav

LIST = "step1"


def dataset() -> tuple:
    recorder.configure(recorder.HERE / f"sentences_{LIST}.jsonl")
    folder = recorder.OUT / "dataset"
    meta = [json.loads(line) for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    return folder, meta


def at_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    g = gcd(16000, sr)
    return resample_poly(audio, 16000 // g, sr // g).astype(np.float32)


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def nepali_chars(text: str) -> list:
    """Letters only: no spaces (Kriti joins and splits words its own way), no punctuation, and the
    spelling variants Kriti mixes up (ँ/ं, ि/ी, ु/ू) folded together."""
    return list("".join(devanagari_key(w) for w in text.split()))


def english_words(text: str) -> list:
    return [k for k in (english_key(w) for w in re.split(r"[\s-]+", text)) if k]


def error_rate(lang: str, reference: str, heard: str) -> float:
    if lang == "en":
        ref, hyp = english_words(reference), english_words(heard)
    else:
        ref, hyp = nepali_chars(reference), nepali_chars(heard)
    return edit_distance(ref, hyp) / max(1, len(ref))


def profile(folder: Path, meta: list, speaker: SpeakerRecognizer) -> np.ndarray:
    embs = []
    for m in meta:
        if m["set"] == "train":
            a, sr = load_wav(folder / "wavs" / f"{m['id']}.wav")
            e = speaker.extract_embedding(at_16k(a, sr))
            if e is not None:
                embs.append(e)
    p = np.mean(embs, axis=0)
    return p / np.linalg.norm(p)


def score(folders: list) -> dict:
    folder, meta = dataset()
    tests = {m["id"]: m for m in meta if m["set"] == "test"}
    recorder.load_engines()
    speaker = SpeakerRecognizer()
    me = profile(folder, meta, speaker)
    real_heard = {}
    for sid, m in tests.items():
        a, sr = load_wav(folder / "wavs" / f"{sid}.wav")
        real_heard[sid] = recorder.heard(a.astype(np.float32), sr, m["lang"])
    results = {}
    for name, clips in [("real", folder / "wavs")] + [(Path(f).name, Path(f)) for f in folders]:
        rows = []
        for sid, m in tests.items():
            path = next(clips.rglob(f"{sid}.wav"), None)  # a model's clips may sit in one folder per language
            if path is None:
                rows.append({"id": sid, "lang": m["lang"], "missing": True})
                continue
            a, sr = load_wav(path)
            a = a.astype(np.float32)
            heard = real_heard[sid] if name == "real" else recorder.heard(a, sr, m["lang"])
            reference = real_heard[sid] if m["lang"] == "mixed" else m["text"]
            emb = speaker.extract_embedding(at_16k(a, sr))
            real_secs = m["secs"]
            rows.append({"id": sid, "lang": m["lang"], "heard": heard,
                         "error": round(error_rate(m["lang"], reference, heard), 3),
                         "similarity": round(float(np.dot(emb, me)), 3) if emb is not None else None,
                         "length": round(len(a) / sr / real_secs, 2)})
        results[name] = rows
        if name != "real":
            (clips / "scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def summary(results: dict) -> dict:
    out = {}
    for name, rows in results.items():
        by = {}
        for lang in ("ne", "en", "mixed"):
            got = [r for r in rows if r["lang"] == lang and not r.get("missing")]
            if got:
                sims = [r["similarity"] for r in got if r["similarity"] is not None]
                by[lang] = {"clips": len(got), "missing": sum(1 for r in rows if r["lang"] == lang and r.get("missing")),
                            "error": round(float(np.mean([r["error"] for r in got])), 3),
                            "similarity": round(float(np.mean(sims)), 3) if sims else None,
                            "length": round(float(np.median([r["length"] for r in got])), 2)}
        out[name] = by
    return out


if __name__ == "__main__":
    res = score(sys.argv[1:])
    print(json.dumps(summary(res), indent=1))

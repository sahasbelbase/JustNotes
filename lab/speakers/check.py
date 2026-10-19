"""How well the live speaker grouping (just_notes.live.Speakers) tells AMI speakers apart.

    PYTHONPATH=. .venv/bin/python lab/speakers/check.py

Cuts stretches of real meetings into the same pause-aligned pieces the app uses, groups them at
several thresholds (with small groups folded in at the end, as the app does), and compares with who
AMI says was talking:
- purity: share of speech whose group's main speaker is the one talking (one person per group)
- coverage: share of each person's speech that sits in their main group (one group per person)
Splitting everyone into many groups scores high purity and low coverage; lumping does the opposite.
"""

import collections
import json
from pathlib import Path

import numpy as np

from just_notes.audio.speaker_recognizer import SpeakerRecognizer
from just_notes.audio.vad import VoiceActivityDetector
from just_notes.live import MIN_SPEAKER_SEC, Speakers
from just_notes.stt.mixed import MIXED_PIECE_SEC
from lab.voice.build_set import load_wav

LAB = Path.home() / "Documents/JustNotes-lab/ami"
STRETCHES = [("ES2004c", 600), ("ES2014b", 900), ("IS1009b", 300), ("TS3003b", 600)]
SECONDS = 240


def pieces(meeting_id, start):
    meeting = json.load(open(LAB / "meetings" / f"{meeting_id}.json"))
    a, sr = load_wav(LAB / "audio" / f"{meeting_id}.Mix-Headset.wav")
    audio = a[start * sr:(start + SECONDS) * sr].astype(np.float32)
    out = []
    for s, e in VoiceActivityDetector.pause_spans(audio, sample_rate=sr, max_chunk_sec=MIXED_PIECE_SEC, min_chunk_sec=1.0):
        talk = collections.Counter()
        for t in meeting["turns"]:
            ov = min(start + e / sr, t["end"]) - max(start + s / sr, t["start"])
            if ov > 0:
                talk[t["speaker"]] += ov
        if talk:
            out.append((audio[s:e], talk.most_common(1)[0][0], (e - s) / sr))
    return out


def score(assigned):
    """assigned: [(group, person, seconds)] -> purity, coverage, groups, people"""
    by_group, by_person = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for g, p, d in assigned:
        by_group[g][p] += d
        by_person[p][g] += d
    total = sum(d for _, _, d in assigned)
    purity = sum(c.most_common(1)[0][1] for c in by_group.values()) / total
    coverage = sum(c.most_common(1)[0][1] for c in by_person.values()) / total
    return purity, coverage, len(by_group), len(by_person)


if __name__ == "__main__":
    recognizer = SpeakerRecognizer()
    data = {m: pieces(m, s) for m, s in STRETCHES}
    embs = {m: [(recognizer.extract_embedding(a) if len(a) >= MIN_SPEAKER_SEC * 16000 else None, p, d) for a, p, d in v]
            for m, v in data.items()}

    class Cached:  # the same embeddings for every threshold
        def __init__(self, items): self.items = iter(items)
        def extract_embedding(self, _): return next(self.items)

    import just_notes.live as live

    for fold in (0.0, 0.02, 0.04, 0.08):
      live.SMALL_GROUP = fold
      print(f"-- groups under {fold:.0%} of the talking folded in")
      for threshold in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
        rows = []
        for m, items in embs.items():
            sp = Speakers(Cached([e for e, _, _ in items if e is not None]), threshold)
            assigned = [(sp.assign(np.zeros(16000 if e is not None else 1, np.float32)), p, d) for e, p, d in items]
            names = sp.final_names()
            rows.append(score([(names.get(g, g), p, d) for g, p, d in assigned]))
        pur, cov = np.mean([r[0] for r in rows]), np.mean([r[1] for r in rows])
        print(f"  threshold {threshold:.2f}: purity {pur:.0%}, coverage {cov:.0%}, F {2 * pur * cov / (pur + cov):.0%}, "
              f"groups found vs people: {[(r[2], r[3]) for r in rows]}")

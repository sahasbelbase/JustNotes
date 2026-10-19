"""Check the copied Kriti engine gives the same transcripts Just Talk saved for the same clips.

    PYTHONPATH=. .venv/bin/python lab/kriti_parity.py [N]
"""
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

from just_notes.paths import model_home
from just_notes.stt.kriti_engine import KritiEngine

LAB = Path.home() / "Documents" / "JustTalk-local-ai"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
rows = [json.loads(line) for line in open(LAB / "ft" / "rec_kriti_pairs.jsonl")][:n]
engine = KritiEngine(model_home("kriti-onnx-v1"))
same, secs, took = 0, 0.0, 0.0
for r in rows:
    with wave.open(str(LAB / "recordings" / f"{r['id']:03d}.wav")) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    t = time.perf_counter()
    text = engine.transcribe(audio, language="ne")
    took += time.perf_counter() - t
    secs += len(audio) / 16000
    if text.strip() == r["kriti"].strip():
        same += 1
    else:
        print(f"{r['id']}: saved {r['kriti']!r}\n{' ' * len(str(r['id']))}  now   {text!r}")
print(f"identical: {same} of {len(rows)} clips, {secs:.0f} s of audio in {took:.1f} s (models from {model_home('kriti-onnx-v1')})")

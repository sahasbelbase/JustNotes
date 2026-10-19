"""Piper "chitwan" Nepali voice (rhasspy/piper-voices ne/ne_NP/chitwan/medium): no-cloning speed/quality baseline.

    ~/Documents/JustNotes-lab/tts/envs/piper/bin/python lab/tts/run_piper_chitwan.py --lines lines.jsonl --out <dir>

Env (built 2026-10-19):
    uv venv ~/Documents/JustNotes-lab/tts/envs/piper --python 3.11
    uv pip install --python ~/Documents/JustNotes-lab/tts/envs/piper/bin/python piper-tts==1.8.0 numpy
Voice (63 MB, public, no login), fetched with SHA-256 check:
    PYTHONPATH=. .venv/bin/python lab/fetch.py tts-piper-chitwan \
        rhasspy/piper-voices:ne/ne_NP/chitwan/medium/ne_NP-chitwan-medium.onnx:~/Documents/JustNotes-lab/tts/models/piper \
        rhasspy/piper-voices:ne/ne_NP/chitwan/medium/ne_NP-chitwan-medium.onnx.json:~/Documents/JustNotes-lab/tts/models/piper

One fixed speaker; --ref-wav/--ref-text are ignored. Piper runs on onnxruntime CPU only, so --device is ignored.
Text goes through espeak-ng's "ne" voice; the phonemes are saved per line so you can see what it did with
Latin words in mixed lines. Output is 22.05 kHz.
"""

from pathlib import Path

import numpy as np

from common import Bench, load_lines, parse_args

VOICE = Path.home() / "Documents/JustNotes-lab/tts/models/piper/ne_NP-chitwan-medium.onnx"

args = parse_args(cloning=False)
lines = load_lines(args.lines)
bench = Bench("piper_chitwan", args, lines, "cpu", cloning=False,
              notes="onnxruntime CPUExecutionProvider (no GPU path); espeak-ng 'ne' phonemizer.")

from piper import PiperVoice  # noqa: E402

with bench.timed("load_s"):
    voice = PiperVoice.load(VOICE)
with bench.timed("warmup_s"):
    list(voice.synthesize("नमस्ते"))

for item in lines:
    with bench.line(item) as rec:
        chunks = list(voice.synthesize(item["text"]))
        rec["audio"] = np.concatenate([c.audio_float_array for c in chunks])
        rec["sr"] = chunks[0].sample_rate
        rec["phonemes"] = " | ".join("".join(c.phonemes) for c in chunks)
bench.finish()

"""Chatterbox Multilingual V3 (ResembleAI/chatterbox, t3_model="v3") zero-shot voice cloning runner.

    ~/Documents/JustNotes-lab/tts/envs/chatterbox/bin/python lab/tts/run_chatterbox_v3.py \
        --lines lines.jsonl --out <dir> --ref-wav ref.wav [--ref-text "..."] [--device mps|cpu]

Env (built 2026-10-19). PyPI chatterbox-tts 0.1.7 has no V3, so it is installed from GitHub source:
    git clone https://github.com/resemble-ai/chatterbox.git   # commit 5de7a54 (2026-07-21)
    git clone https://github.com/resemble-ai/Perth.git        # commit ff1c8ac (2026-09-01), watermark dependency
    echo "resemble-perth @ file://<Perth clone>" > overrides.txt
    uv venv ~/Documents/JustNotes-lab/tts/envs/chatterbox --python 3.11
    uv pip install --python ~/Documents/JustNotes-lab/tts/envs/chatterbox/bin/python --overrides overrides.txt <chatterbox clone>
    (pins torch 2.6.0, transformers 5.2.0, numpy < 2)
Weights (ResembleAI/chatterbox, public, no login), fetched with SHA-256 check into MODEL_DIR:
    ve.pt s3gen.pt t3_mtl23ls_v3.safetensors grapheme_mtl_merged_expanded_v1.json conds.pt Cangjie5_TC.json

Nepali is not a Chatterbox language: ne and mixed lines use language_id "hi" (Hindi) with the Devanagari text
unchanged; en uses "en". Chatterbox does not use a reference transcript, so --ref-text is only recorded.
Library defaults: exaggeration 0.5, cfg_weight 0.5, temperature 0.8; seed 0 per line. The reference is
encoded once and reused. Output is 24 kHz and carries Resemble's Perth watermark (always on in the library).
"""

import os
from pathlib import Path

import torch

from common import Bench, load_lines, parse_args

MODEL_DIR = Path.home() / "Documents/JustNotes-lab/tts/models/chatterbox"
# The tokenizer always builds a Chinese segmenter, which downloads spacy_ontonotes from GitHub on first load,
# and fetches Cangjie5_TC.json through huggingface_hub into MODEL_DIR. Keep both inside the lab folder.
os.environ.setdefault("PKUSEG_HOME", str(MODEL_DIR / "pkuseg"))
LANG = {"ne": "hi", "en": "en", "mixed": "hi"}
PARAMS = dict(exaggeration=0.5, cfg_weight=0.5, temperature=0.8)

args = parse_args(cloning=True)
device = args.device if args.device == "cpu" or torch.backends.mps.is_available() else "cpu"
lines = load_lines(args.lines)
bench = Bench("chatterbox_v3", args, lines, device, cloning=True,
              notes=f"t3_model v3; language map ne->hi, en->en, mixed->hi; {PARAMS}; seed 0 per line; "
                    "ref_text not used by Chatterbox; Perth watermark applied by the library.")

from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402

with bench.timed("load_s"):
    model = ChatterboxMultilingualTTS.from_local(MODEL_DIR, device, t3_model="v3")
with bench.timed("ref_prep_s"):
    model.prepare_conditionals(args.ref_wav, exaggeration=PARAMS["exaggeration"])
with bench.timed("warmup_s"):
    model.generate("Warm up.", language_id="en", **PARAMS)

for item in lines:
    with bench.line(item) as rec:
        torch.manual_seed(0)
        wav = model.generate(item["text"], language_id=LANG.get(item.get("lang"), "hi"), **PARAMS)
        rec["audio"] = wav.squeeze(0).numpy()
        rec["sr"] = model.sr
bench.finish()

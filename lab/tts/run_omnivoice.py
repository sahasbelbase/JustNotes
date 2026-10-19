"""OmniVoice (k2-fsa/OmniVoice) zero-shot voice cloning runner for the TTS bake-off.

    ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python lab/tts/run_omnivoice.py \
        --lines lines.jsonl --out <dir> --ref-wav ref.wav --ref-text "exact transcript" [--device mps|cpu]

Env (built 2026-10-19):
    uv venv ~/Documents/JustNotes-lab/tts/envs/omnivoice --python 3.11
    uv pip install --python ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python \
        torch==2.8.0 torchaudio==2.8.0 omnivoice==0.2.1
    (resolved transformers 5.20.1, numpy 2.4.6)
Weights (k2-fsa/OmniVoice, 3.3 GB, public, no login), fetched with SHA-256 check into MODEL_DIR:
    PYTHONPATH=. .venv/bin/python lab/fetch.py tts-weights-omnivoice k2-fsa/OmniVoice:<file>:<MODEL_DIR>[/audio_tokenizer] ...
    for config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors and
    audio_tokenizer/{config.json,preprocessor_config.json,LICENSE,model.safetensors}

Language IDs from OmniVoice docs/languages.md: Nepali = "npi", English = "en". Mixed lines are passed
unchanged with language "npi" (Nepali is the matrix language). The reference is encoded once and reused for
every line (ref_prep_s). Seed 0 before each line. Output is 24 kHz. On mps the LLM runs in float16 and
OmniVoice itself keeps its audio tokenizer on CPU (it does not support MPS).
"""

from pathlib import Path

import torch

from common import Bench, load_lines, parse_args

MODEL_DIR = Path.home() / "Documents/JustNotes-lab/tts/models/omnivoice"
LANG = {"ne": "npi", "en": "en", "mixed": "npi"}

args = parse_args(cloning=True)
if not args.ref_text:
    raise SystemExit("OmniVoice needs --ref-text (without it, it would download Whisper to transcribe the reference)")
device = args.device if args.device == "cpu" or torch.backends.mps.is_available() else "cpu"
lines = load_lines(args.lines)
bench = Bench("omnivoice", args, lines, device, cloning=True,
              notes="language map ne->npi, en->en, mixed->npi; reference encoded once and reused; seed 0 per line.")

from omnivoice import OmniVoice  # noqa: E402

with bench.timed("load_s"):
    model = OmniVoice.from_pretrained(str(MODEL_DIR), device_map=device,
                                      dtype=torch.float16 if device == "mps" else torch.float32)
with bench.timed("ref_prep_s"):
    prompt = model.create_voice_clone_prompt(ref_audio=args.ref_wav, ref_text=args.ref_text)
with bench.timed("warmup_s"):
    model.generate(text="Warm up.", language="en", voice_clone_prompt=prompt)

for item in lines:
    with bench.line(item) as rec:
        torch.manual_seed(0)
        rec["audio"] = model.generate(text=item["text"], language=LANG.get(item.get("lang"), None),
                                      voice_clone_prompt=prompt)[0]
        rec["sr"] = model.sampling_rate
        if device == "mps":
            torch.mps.synchronize()
bench.finish()

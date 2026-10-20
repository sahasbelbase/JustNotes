"""Clone new people from their enrollment sentences ("clone anyone"): untrained OmniVoice and the
step-150 model fine-tuned on Sahas say each person's 12 test sentences, which they also read themselves.

    PYTHONPATH=. .venv/bin/python lab/voice/build_set.py dad     # once per person: trimmed clips
    ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python lab/tts/clone_people.py dad sister [--device cpu|mps]

Reference per language: the person's two enrollment clips in that language joined with 0.3 s of
silence (one clip alone was 3 to 4 s for a fast reader), resampled to 24 kHz, text joined the same way.
Otherwise the same as the bake-off: language map ne->npi, en->en, mixed->npi, seed 0 before each line,
default settings, cpu float32 by default. The fine-tuned run checks whether training on Sahas's voice
helps Nepali for everyone or pulls other voices toward his.
Output: ~/Documents/JustNotes-lab/tts/people/<person>/<system>/<lang>/<id>.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from math import gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnivoice_ft import LAB, LANG, load_base, load_finetuned  # noqa: E402  (sets offline env first)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from common import Bench  # noqa: E402

STEP150 = LAB / "kaggle" / "out" / "lora-r16" / "lab" / "tts" / "finetune" / "omnivoice" / "runs" / "lora-r16" / "best"
GAP_S = 0.3


def out_root(person: str) -> Path:
    return LAB / "tts" / "people" / person


def make_refs(person: str) -> dict:
    data = LAB / "voice" / person / "dataset"
    meta = [json.loads(s) for s in (data / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    refs = {}
    for lang in ("ne", "en", "mixed"):
        clips = [m for m in meta if m["set"] == "enroll" and m["lang"] == lang]
        parts = []
        for m in clips:
            audio, sr = sf.read(data / "wavs" / f"{m['id']}.wav", dtype="float32")
            g = gcd(24000, sr)
            parts += [resample_poly(audio, 24000 // g, sr // g), np.zeros(int(GAP_S * 24000), np.float32)]
        path = out_root(person) / "refs" / f"{lang}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        joined = np.concatenate(parts[:-1])
        sf.write(path, joined, 24000, subtype="PCM_16")
        refs[lang] = {"ids": [m["id"] for m in clips], "text": " ".join(m["text"] for m in clips),
                      "secs": round(len(joined) / 24000, 2), "wav": str(path)}
    (out_root(person) / "refs" / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    return refs


def say(model, name: str, person: str, refs: dict, device: str) -> None:
    data = LAB / "voice" / person / "dataset"
    tests = [json.loads(s) for s in (data / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    tests = [m for m in tests if m["set"] == "test"]
    for lang, ref in refs.items():
        # The written sentence, not what the checker heard: the clone should say what the person was asked to read
        lines = [{"id": m["id"], "lang": lang, "text": m["written"]} for m in tests if m["lang"] == lang]
        target = out_root(person) / name / lang
        target.mkdir(parents=True, exist_ok=True)
        bench = Bench(name, argparse.Namespace(out=str(target), ref_wav=ref["wav"], ref_text=ref["text"]), lines, device,
                      cloning=True, notes=f"{person}: reference = enrollment clips {ref['ids']} joined; "
                                          "language map ne->npi, en->en, mixed->npi; seed 0 per line.")
        with bench.timed("ref_prep_s"):
            prompt = model.create_voice_clone_prompt(ref_audio=ref["wav"], ref_text=ref["text"])
        for item in lines:
            with bench.line(item) as rec:
                torch.manual_seed(0)
                rec["audio"] = model.generate(text=item["text"], language=LANG[lang], voice_clone_prompt=prompt)[0]
                rec["sr"] = model.sampling_rate
                if device == "mps":
                    torch.mps.synchronize()
            r = bench.data["lines"][-1]
            print(f"  [{person} {name} {lang}] {item['id']}: {r.get('audio_s')} s audio, {r.get('synth_s')} s, "
                  f"{r.get('error', 'ok')}", flush=True)
        bench.finish()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("people", nargs="+")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = p.parse_args()
    dtype = torch.float16 if args.device == "mps" else torch.float32
    refs = {person: make_refs(person) for person in args.people}
    for person, r in refs.items():
        print(person, {lang: x["secs"] for lang, x in r.items()}, flush=True)

    model = load_base(args.device, dtype)
    for person in args.people:
        say(model, "omnivoice", person, refs[person], args.device)
    del model
    model, cfg = load_finetuned(STEP150, args.device, dtype)
    for person in args.people:
        say(model, f"omnivoice_ft_step{cfg['step']}", person, refs[person], args.device)


if __name__ == "__main__":
    main()

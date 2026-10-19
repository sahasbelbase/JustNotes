"""Say Sahas's 30 held-out test sentences with a fine-tuned OmniVoice checkpoint, exactly the way the
zero-shot bake-off did (bakeoff.py + run_omnivoice.py), so the listening test and score.py can compare.

    ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python lab/tts/eval_finetuned.py \
        --checkpoint ~/Documents/JustNotes-lab/tts/finetune/omnivoice/runs/<run>/best [--device cpu|mps]
        [--ids test-ne-01,test-mx-01] [--out DIR]

Same as the bake-off: reference per language from ~/Documents/JustNotes-lab/tts/bakeoff/refs/refs.json
(encoded once per language), language map ne->npi, en->en, mixed->npi, seed 0 before each line,
default generation settings, one warm-up line per language, 24 kHz 16-bit output, timings.json per
language. Default device is cpu in float32, which is how the zero-shot OmniVoice clips were made
(bakeoff.py DEVICE); --device mps uses float16 like run_omnivoice.py does on mps.
Output: ~/Documents/JustNotes-lab/tts/bakeoff/omnivoice_ft_step<N>/<lang>/<id>.wav
The LoRA adapter is merged into the weights before synthesis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnivoice_ft import DATASET, LAB, LANG, REFS, load_finetuned  # noqa: E402  (sets offline env first)

import torch  # noqa: E402

from common import Bench  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="a best/ or checkpoint-<step>/ folder from finetune_omnivoice.py")
    p.add_argument("--out", help="default ~/Documents/JustNotes-lab/tts/bakeoff/omnivoice_ft_step<N>")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--ids", help="comma-separated test ids to do only these (for a quick check)")
    args = p.parse_args()
    device = args.device if args.device == "cpu" or torch.backends.mps.is_available() else "cpu"
    ckpt = Path(args.checkpoint).expanduser().resolve()

    meta = [json.loads(s) for s in (DATASET / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    tests = [m for m in meta if m["set"] == "test"]
    if args.ids:
        wanted = args.ids.split(",")
        unknown = set(wanted) - {m["id"] for m in tests}
        if unknown:
            raise SystemExit(f"not test ids: {sorted(unknown)}")
        tests = [m for m in tests if m["id"] in wanted]
    refs = json.loads(REFS.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    model, cfg = load_finetuned(ckpt, device, torch.float16 if device == "mps" else torch.float32)
    load_s = round(time.perf_counter() - t0, 2)
    name = f"omnivoice_ft_step{cfg['step']}"
    root = Path(args.out).expanduser() if args.out else LAB / "tts" / "bakeoff" / name
    print(f"{ckpt} (step {cfg['step']}, {cfg['method']}) loaded and merged in {load_s} s on {device}; output {root}")

    for lang, ref in refs.items():
        lines = [{"id": m["id"], "lang": lang, "text": m["text"]} for m in tests if m["lang"] == lang]
        if not lines:
            continue
        target = root / lang
        target.mkdir(parents=True, exist_ok=True)
        (target / "lines.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        bench = Bench(name, argparse.Namespace(out=str(target), ref_wav=ref["wav"], ref_text=ref["text"]), lines, device,
                      cloning=True, notes=f"fine-tuned checkpoint {ckpt} (step {cfg['step']}, {cfg['method']}, merged); "
                                          "language map ne->npi, en->en, mixed->npi; reference encoded once and reused; "
                                          "seed 0 per line.")
        bench.data["checkpoint"] = str(ckpt)
        bench.data["load_s"] = load_s
        print(f"[{lang}] {len(lines)} lines, reference {ref['id']}", flush=True)
        with bench.timed("ref_prep_s"):
            prompt = model.create_voice_clone_prompt(ref_audio=ref["wav"], ref_text=ref["text"])
        with bench.timed("warmup_s"):
            model.generate(text="Warm up.", language="en", voice_clone_prompt=prompt)
        for item in lines:
            with bench.line(item) as rec:
                torch.manual_seed(0)
                rec["audio"] = model.generate(text=item["text"], language=LANG.get(item["lang"]), voice_clone_prompt=prompt)[0]
                rec["sr"] = model.sampling_rate
                if device == "mps":
                    torch.mps.synchronize()
            r = bench.data["lines"][-1]
            print(f"  {item['id']}: {r.get('audio_s')} s audio, {r.get('synth_s')} s, {r.get('error', 'ok')}", flush=True)
        bench.finish()


if __name__ == "__main__":
    main()

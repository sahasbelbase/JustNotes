"""How fast OmniVoice says the short lines a call agent needs, by decoding steps and device.

    ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python lab/tts/speed_test.py [--device mps|cpu|cuda]
        [--steps 32,16,8] [--repeats 3] [--checkpoint DIR] [--out DIR]

A call needs the first words out within about a second. OmniVoice is not streaming: it makes the
whole line, then returns. So the number that matters is seconds of wall time per line, and the
real-time factor (wall / audio seconds; below 1 is faster than real time).

Each line runs once as warm-up, then --repeats times with seed 0; the median is reported. The
reference is the same per-language clip as the bake-off (refs.json), encoded once. Default
generation settings except num_step (OmniVoice default 32).
Output: <out>/speed-<device>.json and one wav per line and step count, to listen for quality loss.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnivoice_ft import LAB, LANG, REFS, load_base, load_finetuned  # noqa: E402  (sets offline env first)

import torch  # noqa: E402

from common import write_wav  # noqa: E402

# What the message-taking agent says, short to long. None of these are in the training or test sets.
LINES = [
    ("mixed", "short", "नमस्ते, म सहसको agent हुँ।"),
    ("mixed", "medium", "सहस अहिले busy हुनुहुन्छ, तपाईंको message छोड्नुहोस्।"),
    ("ne", "medium", "तपाईंको नाम र फोन गर्नुको कारण भन्नुहोस्।"),
    ("en", "short", "Hi, this is Sahas's assistant."),
    ("en", "long", "Sahas can't take the call right now. Please tell me your name and what it's about, and I'll pass it on."),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    p.add_argument("--steps", default="32,16,8")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint (speed is the same as the base model)")
    p.add_argument("--out", default=str(LAB / "tts" / "speed"))
    a = p.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.float32 if a.device == "cpu" else torch.float16  # as run_omnivoice.py on mps
    sync = {"mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}.get(a.device, lambda: None)

    t = time.perf_counter()
    if a.checkpoint:
        model, _ = load_finetuned(Path(a.checkpoint).expanduser(), a.device, dtype)
    else:
        model = load_base(a.device, dtype)
    load_s = time.perf_counter() - t
    refs = json.loads(REFS.read_text(encoding="utf-8"))
    prompts = {}
    for lang in {lang for lang, _, _ in LINES}:
        t = time.perf_counter()
        prompts[lang] = model.create_voice_clone_prompt(ref_audio=refs[lang]["wav"], ref_text=refs[lang]["text"])
        print(f"ref {lang}: {time.perf_counter() - t:.2f} s", flush=True)

    rows = []
    for steps in [int(s) for s in a.steps.split(",")]:
        for lang, size, text in LINES:
            def say():
                torch.manual_seed(0)
                audio = model.generate(text=text, language=LANG[lang], voice_clone_prompt=prompts[lang], num_step=steps)[0]
                sync()
                return audio

            say()  # warm-up
            times = []
            for _ in range(a.repeats):
                t = time.perf_counter()
                audio = say()
                times.append(time.perf_counter() - t)
            secs = write_wav(out / f"{a.device}-steps{steps:02d}-{lang}-{size}.wav", audio, model.sampling_rate)
            wall = statistics.median(times)
            rows.append({"steps": steps, "lang": lang, "size": size, "text": text, "audio_s": round(secs, 2),
                         "wall_s": round(wall, 2), "rtf": round(wall / secs, 2), "all_s": [round(x, 2) for x in times]})
            print(f"steps {steps:2d} {lang:5s} {size:6s} {secs:4.1f} s audio in {wall:5.2f} s (RTF {wall / secs:.2f})",
                  flush=True)
    res = {"device": a.device, "dtype": str(dtype), "torch": torch.__version__, "load_s": round(load_s, 1),
           "checkpoint": a.checkpoint, "repeats": a.repeats, "rows": rows}
    (out / f"speed-{a.device}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out / f'speed-{a.device}.json'}")


if __name__ == "__main__":
    main()

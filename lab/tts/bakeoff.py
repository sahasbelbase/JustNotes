"""Zero-shot voice comparison: each model says Sahas's 30 held-out sentences, copying his voice from a
short training clip in the same language, then everything is scored by score.py.

    PYTHONPATH=. .venv/bin/python lab/tts/bakeoff.py run [model ...]   # omnivoice chatterbox_v3 piper_chitwan
    PYTHONPATH=. .venv/bin/python lab/tts/bakeoff.py score

Reference clips: per language, the quietest training clip 6 to 10 s long, preferring ones the checker
heard word for word, resampled to 24 kHz 16-bit for the models. Its text is what he said.
Outputs go to ~/Documents/JustNotes-lab/tts/bakeoff/<model>/<lang>/<id>.wav. Runs offline
(HF_HUB_OFFLINE=1), one model at a time, on the CPU unless --device says otherwise.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from lab.jobs import lab_dir
from lab.recorder import server as recorder
from lab.tts import score as scoring
from lab.voice.build_set import frames_db, load_wav

HERE = Path(__file__).parent
MODELS = {"omnivoice": "omnivoice", "chatterbox_v3": "chatterbox", "piper_chitwan": "piper"}  # runner: env
DEVICE = {"omnivoice": "cpu", "chatterbox_v3": "cpu", "piper_chitwan": "cpu"}


def out_dir() -> Path:
    return lab_dir() / "tts" / "bakeoff"


def pick_references() -> dict:
    folder, meta = scoring.dataset()
    f = recorder.folded()
    refs = {}
    for lang in ("ne", "en", "mixed"):
        best = None
        for m in meta:
            take = f["takes"].get(m["take"], {})
            if m["set"] != "train" or m["lang"] != lang or not 6 <= m["secs"] <= 10:
                continue
            a, sr = load_wav(folder / "wavs" / f"{m['id']}.wav")
            floor = float(np.percentile(frames_db(a, sr), 10))
            # Heard word for word first; mixed takes rarely are (Kriti writes the English in Devanagari),
            # and every kept take's text was confirmed on the review page anyway
            key = (take.get("accuracy") != 1.0, floor)
            if best is None or key < best[0]:
                best = (key, m, a, sr)
        if best is None:
            raise SystemExit(f"no reference clip for {lang}")
        (_, floor), m, a, sr = best
        path = out_dir() / "refs" / f"{lang}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        g = gcd(24000, sr)
        clip = resample_poly(a, 24000 // g, sr // g)
        ints = (np.clip(clip, -1, 1 - 2 ** -15) * 2 ** 15).astype("<i2")
        import wave

        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(ints.tobytes())
        refs[lang] = {"id": m["id"], "text": m["text"], "secs": m["secs"], "floor_db": round(floor, 1), "wav": str(path)}
    (out_dir() / "refs" / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    return refs


def run(models: list) -> None:
    refs = pick_references()
    _, meta = scoring.dataset()
    tests = [m for m in meta if m["set"] == "test"]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(HERE.parents[1])}
    for model in models:
        python = lab_dir() / "tts" / "envs" / MODELS[model] / "bin" / "python"
        for lang, ref in refs.items():
            lines = [{"id": m["id"], "lang": lang, "text": m["text"]} for m in tests if m["lang"] == lang]
            target = out_dir() / model / lang
            target.mkdir(parents=True, exist_ok=True)
            lines_file = target / "lines.jsonl"
            lines_file.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
            cmd = [str(python), str(HERE / f"run_{model}.py"), "--lines", str(lines_file), "--out", str(target),
                   "--ref-wav", ref["wav"], "--ref-text", ref["text"], "--device", DEVICE[model]]
            print(f"[{model} {lang}] {len(lines)} lines, reference {ref['id']}", flush=True)
            done = subprocess.run(cmd, env=env, cwd=HERE, capture_output=True, text=True)
            (target / "log.txt").write_text(done.stdout + "\n" + done.stderr, encoding="utf-8")
            if done.returncode:
                print(f"[{model} {lang}] failed, see {target / 'log.txt'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:] or list(MODELS))
    else:
        folders = [str(p) for p in sorted(out_dir().iterdir()) if p.is_dir() and p.name in MODELS]
        results = scoring.score(folders)
        summary = scoring.summary(results)
        (out_dir() / "results.json").write_text(json.dumps({"summary": summary, "clips": results}, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
        print(json.dumps(summary, indent=1))

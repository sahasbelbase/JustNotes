"""Meeting-notes test: every candidate model writes notes for the same meetings, the same way.

    PYTHONPATH=. .venv/bin/python lab/notes_bench/run.py all [meeting ids...]   # everything, resumable
    PYTHONPATH=. .venv/bin/python lab/notes_bench/run.py worker <model> <approach> <meeting ids...>

Meetings come from ~/Documents/JustNotes-lab/ami/meetings/<id>.json (lab/ami/prepare.py).
Results go to ~/Documents/JustNotes-lab/notes_bench/runs/<model>/<approach>/<meeting>.json, with the
notes (or why there are none), token counts and times. Each model runs in its own process, so
_process.json can record that model's peak memory. Progress shows on the lab dashboard.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from just_notes.paths import model_home
from lab.jobs import Job, lab_dir

# name: (file in local-ai/, what it is)
CANDIDATES = {
    "v6.2-1.7B": ("justtalk-qwen3-1.7b-v6.2-Q8_0.gguf", "Just Talk's own fine-tune of Qwen3-1.7B, Q8_0"),
    "Qwen3-1.7B": ("Qwen3-1.7B-Q8_0.gguf", "Qwen3-1.7B base instruct, Q8_0"),
    "Qwen3-4B-2507": ("Qwen3-4B-Instruct-2507-Q8_0.gguf", "Qwen3-4B Instruct 2507, Q8_0"),
    "Qwen3.5-4B": ("Qwen3.5-4B-Q8_0.gguf", "Qwen3.5-4B, Q8_0"),
    "Gemma4-E4B": ("gemma-4-E4B-it-Q8_0.gguf", "Gemma 4 E4B instruct, Q8_0"),
    "Qwen3.5-9B": ("Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B, Q4_K_M"),
}
# Apple's on-device model (lab/notes_bench/apple): no file, built into macOS 26+. Run on its own:
#     PYTHONPATH=. .venv/bin/python lab/notes_bench/run.py worker Apple-FM chunked <meeting ids...>
APPLE = "Apple-FM"
APPROACHES = ("single", "chunked")
# Left out on purpose, with the reason shown on the dashboard
SKIP = {("v6.2-1.7B", "chunked"): "v6.2 gave no usable notes for 9 of 10 meetings in one call: it copies the transcript back "
                                  "(its cleanup training), which shorter parts won't change"}
N_CTX = 32768
# 1: the prompt didn't show the JSON shape and a grammar held the answer to it (most lists came back empty).
# 2: the shape is in the prompt, the model writes freely, and the answer is read leniently.
PROMPT_VERSION = 2


def out_dir() -> Path:
    return lab_dir() / "notes_bench" / "runs"


def meetings_dir() -> Path:
    return lab_dir() / "ami" / "meetings"


def model_file(name: str) -> Path:
    file = CANDIDATES[name][0]
    return model_home(f"local-ai/{file}") / "local-ai" / file


def peak_memory_bytes() -> int:
    """This process's peak physical footprint (macOS), which counts the GPU's share of unified memory."""
    class RusageInfoV4(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("fields", ctypes.c_uint64 * 40)]

    info = RusageInfoV4()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        return 0
    return int(info.fields[28])  # ri_lifetime_max_phys_footprint


def worker(model: str, approach: str, ids: list) -> None:
    from just_notes.notes.summarize import NotesError, NotesModel, summarize

    folder = out_dir() / model / approach
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if model == APPLE:
        from lab.notes_bench.apple.model import AppleModel

        m = AppleModel()
    else:
        m = NotesModel(model_file(model), n_ctx=N_CTX)
    for mid in ids:
        meeting = json.loads((meetings_dir() / f"{mid}.json").read_text(encoding="utf-8"))
        record = {"model": model, "approach": approach, "meeting": mid, "file": m.path.name, "n_ctx": N_CTX,
                  "prompt_version": PROMPT_VERSION}
        t = time.time()
        try:
            notes = summarize(m, meeting["turns"], approach)
            record.update(notes=notes.data, stats=notes.stats.__dict__, raw=notes.raw)
        except NotesError as e:
            record.update(error=str(e), stats=e.stats.__dict__ if e.stats else None, raw=[e.raw])
        except ValueError as e:  # the transcript doesn't fit
            record.update(error=str(e))
        record["wall_sec"] = round(time.time() - t, 2)
        (folder / f"{mid}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"done": mid, "ok": "notes" in record, "sec": record["wall_sec"]}), flush=True)
    (folder / "_process.json").write_text(json.dumps({"load_sec": round(m.load_sec, 2), "peak_memory_bytes": peak_memory_bytes(),
                                                      "wall_sec": round(time.time() - started, 1), "meetings": ids}), encoding="utf-8")


def run_all(ids: list) -> None:
    if not ids:
        ids = sorted(p.stem for p in meetings_dir().glob("*.json") if p.stem != "index")
    plan = [(m, a) for a in APPROACHES for m in CANDIDATES if model_file(m).exists() and (m, a) not in SKIP]
    missing = [m for m in CANDIDATES if not model_file(m).exists()]
    total = len(plan) * len(ids)
    job = Job("notes-bench", "Meeting notes test", total=total, unit="runs")
    done, failed = 0, 0
    items = [{"name": f"{m} ({a})", "state": "waiting"} for m, a in plan]
    skipped = "; ".join(f"{m} ({a}) left out: {why}" for (m, a), why in SKIP.items())
    if missing:
        skipped += f". Not downloaded yet, left out: {', '.join(missing)}"
    job.update(note=skipped)
    for i, (model, approach) in enumerate(plan):
        todo = [mid for mid in ids if not (out_dir() / model / approach / f"{mid}.json").exists()]
        done += len(ids) - len(todo)
        if not todo:
            items[i]["state"] = "done earlier"
            continue
        items[i]["state"] = "running"
        job.update(force=True, done=done, items=items)
        proc = subprocess.Popen([sys.executable, __file__, "worker", model, approach, *todo], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2])})
        ok = 0
        for line in proc.stdout:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done += 1
            ok += r["ok"]
            failed += not r["ok"]
            items[i]["state"] = f"running: {ok} of {len(todo)} usable so far"
            job.update(done=done, items=items, note=f"{failed} runs gave no usable notes so far. {skipped}")
        proc.wait()
        items[i]["state"] = f"done: {ok} of {len(todo)} usable" if proc.returncode == 0 else f"crashed (exit {proc.returncode})"
        job.update(force=True, done=done, items=items)
    job.finish("done", note=f"{failed} runs gave no usable notes. {skipped}")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        run_all(sys.argv[2:])

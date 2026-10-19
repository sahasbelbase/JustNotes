"""Shared bits for the TTS bake-off runners (standard library + numpy only, so every env can import it).

Each run_<name>.py does: args = parse_args(); lines = load_lines(args.lines); bench = Bench(...);
load the model inside `with bench.timed("load_s"):` (and optionally ref_prep_s, warmup_s), then for each line
`with bench.line(item) as rec:` synthesize and set rec["audio"] and rec["sr"]; finally bench.finish().
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import sys
import time
import wave
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# Weights cache lives in the lab folder, downloads are anonymous (no saved HF token is sent), no telemetry.
# Set HF_HUB_OFFLINE=1 once the weights are downloaded to be sure nothing goes out.
os.environ.setdefault("HF_HOME", str(Path.home() / "Documents" / "JustNotes-lab" / "tts" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for lab.jobs
try:
    from lab.jobs import Job
except ImportError:  # progress page is optional
    Job = None


def parse_args(cloning: bool) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--lines", required=True, help='JSONL, one {"id", "lang": ne|en|mixed, "text"} per line')
    p.add_argument("--out", required=True)
    p.add_argument("--ref-wav", help="reference voice (cloning models only)")
    p.add_argument("--ref-text", help="exact transcript of --ref-wav (cloning models only)")
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = p.parse_args()
    if cloning and not args.ref_wav:
        p.error("this model clones a voice: --ref-wav is required")
    return args


def load_lines(path: str) -> list:
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def write_wav(path: Path, audio, sr: int) -> float:
    """Write mono float audio as 16-bit PCM. Returns the duration in seconds."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return len(a) / sr


def peak_memory() -> dict:
    """ru_maxrss (resident set) and macOS lifetime peak physical footprint, which also counts Metal/MPS memory."""
    out = {"maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}  # bytes on macOS
    try:
        buf = (ctypes.c_uint64 * 64)()
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        if libc.proc_pid_rusage(ctypes.c_int(os.getpid()), 4, ctypes.byref(buf)) == 0:  # RUSAGE_INFO_V4
            out["peak_phys_footprint_mb"] = round(buf[2 + 28] / 2**20, 1)  # 16-byte uuid = 2 slots, then field 28
    except OSError:
        pass
    return out


class Bench:
    def __init__(self, name: str, args, lines: list, device: str, cloning: bool, notes: str = ""):
        self.out = Path(args.out).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = {"model": name, "device": device, "cloning": cloning, "notes": notes,
                     "ref_wav": args.ref_wav if cloning else None, "ref_text": args.ref_text if cloning else None,
                     "load_s": None, "lines": []}
        if not cloning and (args.ref_wav or args.ref_text):
            self.data["notes"] += " --ref-wav/--ref-text ignored: this model cannot clone a voice."
        self.job = Job(f"tts-{name}", f"TTS {name}: {len(lines)} lines", total=len(lines), unit="lines") if Job else None

    @contextmanager
    def timed(self, key: str):
        """Time a setup step: load_s (model load), ref_prep_s (encode the reference once), warmup_s (one throwaway line)."""
        t0 = time.perf_counter()
        yield
        self.data[key] = round(time.perf_counter() - t0, 2)

    @contextmanager
    def line(self, item: dict):
        rec = {"id": item["id"], "lang": item.get("lang"), "text": item["text"]}
        t0 = time.perf_counter()
        try:
            yield rec
            rec["synth_s"] = round(time.perf_counter() - t0, 3)
            secs = write_wav(self.out / f"{item['id']}.wav", rec.pop("audio"), rec["sr"])
            rec["audio_s"] = round(secs, 3)
            rec["rtf"] = round(rec["synth_s"] / secs, 4) if secs else None
        except Exception as e:  # keep going: one bad line should not end a long run
            rec.pop("audio", None)
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"[{item['id']}] FAILED: {rec['error']}", file=sys.stderr)
        rec["device"] = self.data["device"]
        self.data["lines"].append(rec)
        if self.job:
            self.job.update(done=len(self.data["lines"]), note=f"{item['id']}: {rec.get('rtf', 'failed')} RTF")
        self.save()

    def save(self):
        ok = [r for r in self.data["lines"] if "rtf" in r]
        self.data["total_synth_s"] = round(sum(r["synth_s"] for r in ok), 3)
        self.data["total_audio_s"] = round(sum(r["audio_s"] for r in ok), 3)
        self.data["mean_rtf"] = round(self.data["total_synth_s"] / self.data["total_audio_s"], 4) if ok else None
        self.data["peak_memory"] = {**peak_memory(), "measure": "resource.getrusage(RUSAGE_SELF).ru_maxrss and "
                                    "proc_pid_rusage ri_lifetime_max_phys_footprint (includes MPS/Metal memory)"}
        (self.out / "timings.json").write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    def finish(self):
        self.save()
        if self.job:
            failed = sum("error" in r for r in self.data["lines"])
            self.job.finish("failed" if failed else "done", note=f"mean RTF {self.data['mean_rtf']}, {failed} failed")

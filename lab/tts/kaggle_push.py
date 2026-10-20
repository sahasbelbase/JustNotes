"""Train OmniVoice on a Kaggle GPU instead of this Mac.

    PY=~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python
    $PY lab/tts/kaggle_push.py data                 # upload the voice tokens + 3 refs (private dataset)
    $PY lab/tts/kaggle_push.py code                 # upload lab code (again after every code change)
    $PY lab/tts/kaggle_push.py run smoke --gpu NvidiaL4 -- --steps 600 --stop-after 40 ...
    $PY lab/tts/kaggle_push.py status
    $PY lab/tts/kaggle_push.py fetch smoke          # output -> ~/Documents/JustNotes-lab/kaggle/out/<run>
    $PY lab/tts/kaggle_push.py audit                # measure public Nepali speech sets (CPU, kaggle_data_audit.py)
    $PY lab/tts/kaggle_push.py status|fetch audit   # same, for the audit notebook
    $PY lab/tts/kaggle_push.py multispk ms-r16 -- --steps 1000 ...   # many-speaker Nepali LoRA (kaggle_multispk.py)
    $PY lab/tts/kaggle_push.py status|fetch multispk

Reads KAGGLE_API_TOKEN from the repo's .env. Both datasets and the notebook are private.
Only the audio tokens of the TRAIN clips (dev split included) and the 3 reference clips go up: no test
clips, no raw recordings. The model weights are downloaded on Kaggle from Hugging Face.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAB = Path(os.environ.get("JUSTNOTES_LAB") or Path.home() / "Documents" / "JustNotes-lab")
STAGE = LAB / "kaggle"
USER = "sahasbelbase"
VOICE_DS = f"{USER}/justnotes-voice-ft"
CODE_DS = f"{USER}/justnotes-lab-code"
KERNEL = f"{USER}/justnotes-omnivoice-ft"
AUDIT_KERNEL = f"{USER}/justnotes-nepali-data-audit"
MULTI_KERNEL = f"{USER}/justnotes-omnivoice-multispk"
CODE_FILES = ["lab/jobs.py", "lab/tts/common.py", "lab/tts/omnivoice_ft.py", "lab/tts/finetune_omnivoice.py"]
KAGGLE = shutil.which("kaggle") or str(Path.home() / ".local" / "bin" / "kaggle")


def kaggle(*args, check=True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    for line in (REPO / ".env").read_text().splitlines():  # KAGGLE_API_TOKEN=..., with or without export, or a bare KGAT_ key
        line = line.strip().removeprefix("export ").strip()
        if line.startswith("KAGGLE_API_TOKEN="):
            env["KAGGLE_API_TOKEN"] = line.split("=", 1)[1].strip().strip('"')
        elif line.startswith("KGAT_"):
            env["KAGGLE_API_TOKEN"] = line
    print("+ kaggle", " ".join(args), flush=True)
    return subprocess.run([KAGGLE, *args], check=check, env=env)


def upload(folder: Path, ds: str, title: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"id": ds, "title": title, "licenses": [{"name": "unknown"}]}, indent=1))
    exists = kaggle("datasets", "status", ds, check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(folder), "-m", "update", "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(folder), "-r", "zip")  # private unless --public


def stage_data() -> Path:
    src = LAB / "tts" / "finetune" / "omnivoice" / "data" / "tokens"
    out = STAGE / "voice"
    shutil.rmtree(out, ignore_errors=True)
    for split in ("train", "dev"):
        tar, jsonl, count, secs = (src / split / "data.lst").read_text().split()
        d = out / "tokens" / split
        d.mkdir(parents=True)
        if any(line and json.loads(line)["id"].startswith("test")
               for line in Path(jsonl).read_text(encoding="utf-8").splitlines()):
            raise SystemExit(f"refusing: a test clip is listed in {jsonl}")
        shutil.copy(tar, d / "shard-000000.tokens")  # not .tar: Kaggle unpacks archives in datasets
        shutil.copy(jsonl, d / Path(jsonl).name)
        (d / "count.txt").write_text(f"{count} {secs}\n")
    refs = LAB / "tts" / "bakeoff" / "refs"
    (out / "refs").mkdir()
    for f in ("refs.json", "ne.wav", "en.wav", "mixed.wav"):
        shutil.copy(refs / f, out / "refs" / f)
    (out / "voice_ft.json").write_text(json.dumps({"what": "OmniVoice fine-tune tokens, train+dev only"}))
    return out


def stage_code() -> Path:
    out = STAGE / "code"
    shutil.rmtree(out, ignore_errors=True)
    for f in CODE_FILES:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, out / f)
    (out / "lab_code.json").write_text(json.dumps({"files": CODE_FILES}))
    return out


def push_run(run: str, gpu: str, ft_args: list, script: str = "kaggle_train.py", kernel: str = KERNEL) -> None:
    out = STAGE / ("kernel" if kernel == KERNEL else kernel.split("/")[1])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    body = (REPO / "lab" / "tts" / script).read_text()
    args = ["--run", run, *ft_args]
    if "--precision" not in ft_args and gpu in ("NvidiaTeslaT4", "NvidiaTeslaP100"):
        args += ["--precision", "fp16"]  # no bf16 on these
    body = body.replace('"__ARGS__"', repr(json.dumps(args)), 1)
    (out / script).write_text(body)
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel, "title": kernel.split("/")[1], "code_file": script, "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": gpu, "dataset_sources": [VOICE_DS, CODE_DS], "competition_sources": [],
        "kernel_sources": []}, indent=1))
    kaggle("kernels", "push", "-p", str(out), "--accelerator", gpu)
    (STAGE / "last_run.json").write_text(json.dumps({"run": run, "gpu": gpu, "args": args}))


def push_audit() -> None:
    out = STAGE / "audit-kernel"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy(REPO / "lab" / "tts" / "kaggle_data_audit.py", out / "kaggle_data_audit.py")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": AUDIT_KERNEL, "title": "justnotes-nepali-data-audit", "code_file": "kaggle_data_audit.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1))
    kaggle("kernels", "push", "-p", str(out))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "data":
        upload(stage_data(), VOICE_DS, "justnotes-voice-ft")
    elif cmd == "code":
        upload(stage_code(), CODE_DS, "justnotes-lab-code")
    elif cmd == "run":
        rest = sys.argv[2:]
        ft_args = rest[rest.index("--") + 1:] if "--" in rest else []
        head = rest[:rest.index("--")] if "--" in rest else rest
        gpu = head[head.index("--gpu") + 1] if "--gpu" in head else "NvidiaL4"
        push_run(head[0], gpu, ft_args)
    elif cmd == "audit":
        push_audit()
    elif cmd == "multispk":
        rest = sys.argv[2:]
        ft_args = rest[rest.index("--") + 1:] if "--" in rest else []
        push_run(rest[0], "NvidiaTeslaT4", ft_args, "kaggle_multispk.py", MULTI_KERNEL)
    elif cmd == "status":
        kaggle("kernels", "status", {"audit": AUDIT_KERNEL, "multispk": MULTI_KERNEL}.get(sys.argv[2] if sys.argv[2:] else "", KERNEL))
    elif cmd == "fetch":
        dest = STAGE / "out" / sys.argv[2]
        dest.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", {"audit": AUDIT_KERNEL, "multispk": MULTI_KERNEL}.get(sys.argv[2], KERNEL), "-p", str(dest), "-o")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

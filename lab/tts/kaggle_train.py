"""Runs on Kaggle (pushed by kaggle_push.py, which fills in ARGS): set up the lab layout under
/kaggle/working, fetch the OmniVoice weights pinned to the revision on the Mac, then call
finetune_omnivoice.py unchanged with --device cuda. Everything under /kaggle/working comes back as output.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ARGS = "__ARGS__"  # finetune_omnivoice.py arguments, a JSON list
MODEL_REPO = "k2-fsa/OmniVoice"
MODEL_REV = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"  # same model.safetensors sha256 as ~/Documents/JustNotes-lab
PIP = ["omnivoice==0.2.1", "transformers==5.20.1"]  # versions in the Mac env

LAB = Path("/kaggle/working/lab")
MODEL_TMP = Path("/tmp/omnivoice")  # 3 GB: kept out of the saved output


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def find(marker: str) -> Path:
    """Dataset mount paths differ between Kaggle versions, so look for the marker file."""
    for p in Path("/kaggle/input").rglob(marker):
        return p.parent
    raise SystemExit(f"{marker} not found under /kaggle/input")


def main():
    sh("nvidia-smi")
    sh(sys.executable, "-m", "pip", "install", "-q", *PIP)
    voice, code = find("voice_ft.json"), find("lab_code.json")
    sh("find", str(voice), str(code), "-maxdepth", "4")

    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_REPO, revision=MODEL_REV, local_dir=str(MODEL_TMP))

    # Same layout as the Mac, with the paths inside data.lst and refs.json pointed here
    (LAB / "tts" / "models").mkdir(parents=True, exist_ok=True)
    link = LAB / "tts" / "models" / "omnivoice"
    if not link.exists():
        link.symlink_to(MODEL_TMP)
    data = LAB / "tts" / "finetune" / "omnivoice" / "data"
    for split in ("train", "dev"):
        d = data / "tokens" / split
        (d / "audios").mkdir(parents=True, exist_ok=True)
        (d / "txts").mkdir(parents=True, exist_ok=True)
        tar = voice / "tokens" / split / "shard-000000.tokens"  # a tar file, see kaggle_push.py
        jsonl = voice / "tokens" / split / "shard-000000.jsonl"
        count, secs = (voice / "tokens" / split / "count.txt").read_text().split()
        (d / "data.lst").write_text(f"{tar} {jsonl} {count} {secs}\n")
    refs_dir = LAB / "tts" / "bakeoff" / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    refs = json.loads((voice / "refs" / "refs.json").read_text(encoding="utf-8"))
    for lang, r in refs.items():
        r["wav"] = str(voice / "refs" / f"{lang}.wav")
    (refs_dir / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")

    env = dict(os.environ, JUSTNOTES_LAB=str(LAB), HF_HOME="/tmp/hf", PYTHONUNBUFFERED="1")
    import torch

    print(f"torch {torch.__version__}, cuda {torch.version.cuda}, gpu {torch.cuda.get_device_name(0)}", flush=True)
    try:
        subprocess.run([sys.executable, str(code / "lab" / "tts" / "finetune_omnivoice.py"), *json.loads(ARGS),
                        "--device", "cuda"], check=True, env=env, cwd=str(code))
    finally:
        link.unlink()  # never save the model weights as output


if __name__ == "__main__":
    main()

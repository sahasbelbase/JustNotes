#!/usr/bin/env python3
"""Download and verify all models needed by Just Notes in one command.

Downloads:
1. Kriti Nepali STT (onnx-v1, ~475 MB) from github.com/sahasbelbase/kriti (verified via SHA256SUMS.txt)
2. WeSpeaker CAM++ speaker embedding ONNX (~28 MB) from Hugging Face (verified via SHA256)
3. JustTalk Qwen3-1.7B v6.2 translator (1.83 GB) from huggingface.co/SahasBelbase/justtalk-qwen3-1.7b-gguf (verified via SHA256)

Usage:
  uv run python scripts/download_models.py
  uv run python scripts/download_models.py --check-only
  uv run python scripts/download_models.py --skip-qwen
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from just_notes.ai.local_model import MODEL_FILE as QWEN_FILE
from just_notes.ai.local_model import MODEL_SHA256 as QWEN_SHA256
from just_notes.ai.local_model import MODEL_SIZE as QWEN_SIZE
from just_notes.ai.local_model import download_model as download_qwen
from just_notes.audio.speaker_recognizer import SpeakerRecognizer
from just_notes.paths import model_home, models_dir
from just_notes.stt.kriti_engine import KRITI_FILES, download_kriti, is_kriti_downloaded, kriti_model_dir


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_models(check_qwen: bool = True) -> List[Tuple[str, bool, str]]:
    """Verify required models exist (in JustNotes or JustTalk models dir) and pass size/SHA256 checks."""
    results: List[Tuple[str, bool, str]] = []

    kriti_home = model_home("kriti-onnx-v1")
    if is_kriti_downloaded(kriti_home):
        kdir = kriti_model_dir(kriti_home)
        total_mb = sum((kdir / f).stat().st_size for f in KRITI_FILES) / 1e6
        results.append(("Kriti Nepali STT (kriti-onnx-v1)", True, f"{total_mb:.1f} MB at {kdir}"))
    else:
        results.append(("Kriti Nepali STT (kriti-onnx-v1)", False, f"Missing files in {kriti_model_dir(models_dir())}"))

    cam_home = model_home("wespeaker/voxceleb_CAM++.onnx")
    cam_path = cam_home / "wespeaker" / "voxceleb_CAM++.onnx"
    if cam_path.exists() and _sha256(cam_path) == SpeakerRecognizer.MODEL_SHA256:
        results.append(("CAM++ Speaker Embeddings", True, f"{cam_path.stat().st_size / 1e6:.1f} MB (SHA256 OK) at {cam_path}"))
    elif cam_path.exists():
        results.append(("CAM++ Speaker Embeddings", False, f"SHA256 mismatch at {cam_path}"))
    else:
        results.append(("CAM++ Speaker Embeddings", False, f"Missing at {cam_path}"))

    if check_qwen:
        qwen_rel = f"local-ai/{QWEN_FILE}"
        qwen_path = model_home(qwen_rel) / qwen_rel
        if qwen_path.exists() and qwen_path.stat().st_size == QWEN_SIZE and _sha256(qwen_path) == QWEN_SHA256:
            results.append((f"On-device Qwen ({QWEN_FILE})", True, f"{qwen_path.stat().st_size / 1e9:.2f} GB (SHA256 OK) at {qwen_path}"))
        elif qwen_path.exists():
            results.append((f"On-device Qwen ({QWEN_FILE})", False, f"Incomplete or SHA256 mismatch at {qwen_path}"))
        else:
            results.append((f"On-device Qwen ({QWEN_FILE})", False, f"Missing at {qwen_path}"))

    return results


def download_all(skip_qwen: bool = False, with_whisper: bool = False) -> int:
    dest = models_dir()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Models directory: {dest}")

    # 1. Kriti
    kriti_home = model_home("kriti-onnx-v1")
    if is_kriti_downloaded(kriti_home):
        print(f"[ok] Kriti Nepali STT already complete at {kriti_model_dir(kriti_home)}")
    else:
        print("[dl] Downloading Kriti Nepali STT (onnx-v1, ~475 MB) from github.com/sahasbelbase/kriti ...")
        ok, msg = download_kriti(dest, progress=lambda p: print(f"\r     {p * 100:5.1f}%", end="", flush=True))
        print()
        if not ok:
            print(f"[err] {msg}", file=sys.stderr)
            return 1
        print(f"[ok] {msg}")

    # 2. CAM++
    cam_home = model_home("wespeaker/voxceleb_CAM++.onnx")
    cam_path = cam_home / "wespeaker" / "voxceleb_CAM++.onnx"
    if cam_path.exists() and _sha256(cam_path) == SpeakerRecognizer.MODEL_SHA256:
        print(f"[ok] CAM++ speaker model already verified at {cam_path}")
    else:
        print("[dl] Downloading CAM++ speaker model (~28 MB) from Hugging Face ...")
        rec = SpeakerRecognizer(model_path=str(dest / "wespeaker" / "voxceleb_CAM++.onnx"))
        ok, msg = rec.download(progress=lambda p: print(f"\r     {p * 100:5.1f}%", end="", flush=True))
        print()
        if not ok:
            print(f"[err] {msg}", file=sys.stderr)
            return 1
        print(f"[ok] {msg}")

    # 3. On-device Qwen3-1.7B v6.2
    if not skip_qwen:
        qwen_rel = f"local-ai/{QWEN_FILE}"
        qwen_path = model_home(qwen_rel) / qwen_rel
        if qwen_path.exists() and qwen_path.stat().st_size == QWEN_SIZE and _sha256(qwen_path) == QWEN_SHA256:
            print(f"[ok] On-device Qwen model already verified at {qwen_path}")
        else:
            print(f"[dl] Downloading {QWEN_FILE} (1.83 GB) from huggingface.co/SahasBelbase/justtalk-qwen3-1.7b-gguf ...")
            ok, msg = download_qwen(dest, progress=lambda p: print(f"\r     {p * 100:5.1f}%", end="", flush=True))
            print()
            if not ok:
                print(f"[err] {msg}", file=sys.stderr)
                return 1
            print(f"[ok] {msg}")

    # 4. Optional Whisper small.en for source runs / Windows
    if with_whisper:
        whisper_dir = model_home("small.en") / "small.en"
        if whisper_dir.exists() and any(whisper_dir.iterdir()):
            print(f"[ok] Whisper small.en already present at {whisper_dir}")
        else:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                print("[warn] faster-whisper not installed; skipping small.en", file=sys.stderr)
            else:
                print("[dl] Downloading Whisper small.en (~500 MB)...")
                out_dir = dest / "small.en"
                out_dir.mkdir(parents=True, exist_ok=True)
                WhisperModel("small.en", device="cpu", compute_type="int8", download_root=str(out_dir))
                print(f"[ok] Whisper small.en ready in {out_dir}")

    print("\n==> Verification Summary")
    all_ok = True
    for name, ok, detail in verify_models(check_qwen=not skip_qwen):
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify all Just Notes models.")
    parser.add_argument("--check-only", action="store_true", help="Only verify existing model files without downloading.")
    parser.add_argument("--skip-qwen", action="store_true", help="Skip the 1.83 GB Qwen3-1.7B GGUF translator download.")
    parser.add_argument("--with-whisper", action="store_true", help="Also download Whisper small.en for source/Windows runs.")
    args = parser.parse_args(argv)

    if args.check_only:
        all_ok = True
        for name, ok, detail in verify_models(check_qwen=not args.skip_qwen):
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
            if not ok:
                all_ok = False
        return 0 if all_ok else 1

    return download_all(skip_qwen=args.skip_qwen, with_whisper=args.with_whisper)


if __name__ == "__main__":
    raise SystemExit(main())

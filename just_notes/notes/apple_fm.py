"""Apple's built-in on-device foundation model (macOS 26+, zero download) for Just Notes.

Runs in a small Swift helper (apple_fm.swift, compiled on first use to ~/Library/Application Support/JustNotes/bin/apple_fm).
Matches the NotesModel interface (path, n_ctx, load_sec, notes()).
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from ..paths import app_data_dir
from .summarize import CallStats, NotesError, read_answer

APPLE_MODEL_NAME = "apple-intelligence"
_APPLE_FM_AVAILABLE = False


def get_apple_fm_bin() -> Optional[Path]:
    """Compile or locate the apple_fm helper executable."""
    if sys.platform != "darwin":
        return None

    # Check bundled app binary first (PyInstaller frozen app)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        candidates = [
            exe_dir.parent / "Frameworks" / "bin" / "apple_fm",
            exe_dir.parent / "Frameworks" / "apple_fm",
            exe_dir / "bin" / "apple_fm",
            exe_dir / "apple_fm",
            exe_dir / "_internal" / "bin" / "apple_fm",
            exe_dir / "_internal" / "apple_fm",
            Path(getattr(sys, "_MEIPASS", "")) / "bin" / "apple_fm",
            Path(getattr(sys, "_MEIPASS", "")) / "apple_fm",
        ]
        for c in candidates:
            if c.exists() and os.access(c, os.X_OK):
                return c

    bin_dir = app_data_dir() / "bin"
    bin_path = bin_dir / "apple_fm"
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path

    source = Path(__file__).parent / "apple_fm.swift"
    if not source.exists():
        return None
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        if not bin_path.exists() or bin_path.stat().st_mtime < source.stat().st_mtime:
            subprocess.run(["swiftc", "-O", "-o", str(bin_path), str(source)], check=True, timeout=60)
        return bin_path
    except Exception:
        return None


def is_apple_fm_available() -> bool:
    """Return True if Apple FoundationModels is available on this Mac."""
    global _APPLE_FM_AVAILABLE
    if _APPLE_FM_AVAILABLE:
        return True
    exe = get_apple_fm_bin()
    if not exe or not exe.exists():
        return False
    proc = None
    try:
        proc = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if proc.stdout is None:
            return False
        ready, _, _ = select.select([proc.stdout], [], [], 3.0)
        if not ready:
            return False
        line = proc.stdout.readline()
        data = json.loads(line)
        avail = bool(data.get("ready"))
        if avail:
            _APPLE_FM_AVAILABLE = True
        return avail
    except Exception:
        return False
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except Exception:
                    pass


class AppleModel:
    """Apple's SystemLanguageModel acting as a drop-in replacement for NotesModel."""

    def __init__(self):
        started = time.time()
        self.path = Path(APPLE_MODEL_NAME)
        self.proc = None
        exe = get_apple_fm_bin()
        if not exe or not exe.exists():
            raise RuntimeError("apple_fm helper binary could not be built or found")
        self.proc = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            if self.proc.stdout is None:
                raise RuntimeError("apple_fm helper failed to open stdout")
            ready, _, _ = select.select([self.proc.stdout], [], [], 5.0)
            if not ready:
                raise RuntimeError("apple_fm helper timed out during startup")
            line = self.proc.stdout.readline()
            hello = json.loads(line)
            if "error" in hello:
                raise RuntimeError(hello["error"])
        except Exception:
            self.close()
            raise
        self.n_ctx = hello.get("context_size", 8192)
        self.load_sec = time.time() - started

    def close(self) -> None:
        if hasattr(self, "proc") and self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=1)
                except Exception:
                    pass
            self.proc = None

    def __del__(self):
        self.close()

    def _ask(self, system: str, user: str, max_tokens: int, shaped: bool = False) -> dict:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("apple_fm helper process is not running")
        self.proc.stdin.write(json.dumps({"system": system, "user": user, "max_tokens": max_tokens, "shaped": shaped}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("apple_fm helper exited unexpectedly")
        return json.loads(line)

    def notes(self, system: str, user: str, max_tokens: int = 1500) -> tuple:
        """(notes dict as the model wrote it, CallStats, raw text), matching NotesModel.notes."""
        stats, raw = CallStats(), ""
        for shaped in (False, True):
            answer = self._ask(system, user, max_tokens, shaped)
            stats.add(
                CallStats(
                    prompt_tokens=answer.get("prompt_tokens", 0),
                    output_tokens=answer.get("output_tokens", 0),
                    total_sec=answer.get("sec", 0.0),
                    output_sec=answer.get("sec", 0.0),
                    calls=1,
                )
            )
            if "error" in answer and "exceededContextWindowSize" in answer["error"]:
                raise ValueError(f"prompt doesn't fit in {self.n_ctx}: {answer['error'][:200]}")
            text = answer.get("text") or f"(error: {answer.get('error', '')[:300]})"
            raw = text if not shaped else raw + "\n----- again, held to the shape -----\n" + text
            data = read_answer(answer.get("text", ""))
            if data is not None:
                return data, stats, raw
        raise NotesError("not readable", stats, raw)

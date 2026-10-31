"""Captures call and system audio (Zoom, Google Meet, Teams) at 16 kHz mono float32.

Uses the compiled call_audio ScreenCaptureKit helper binary.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..paths import app_data_dir

SAMPLE_RATE = 16000


def get_call_audio_bin() -> Optional[Path]:
    if sys.platform != "darwin":
        return None
    bin_dir = app_data_dir() / "bin"
    bin_path = bin_dir / "call_audio"
    source = Path(__file__).parent / "call_audio.swift"
    if not source.exists():
        return None
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        if not bin_path.exists() or bin_path.stat().st_mtime < source.stat().st_mtime:
            subprocess.run(["swiftc", "-O", "-o", str(bin_path), str(source)], check=True, timeout=60)
        return bin_path
    except Exception:
        return None


@lru_cache(maxsize=1)
def is_call_audio_available() -> bool:
    if sys.platform != "darwin":
        return False
    exe = get_call_audio_bin()
    return bool(exe and exe.exists())


class CallAudioRecorder:
    """Streams and records online call / system audio at 16 kHz mono float32."""

    def __init__(self):
        self._chunks: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self.paused = False
        self.level_db = -90.0

    def start(self) -> bool:
        exe = get_call_audio_bin()
        if not exe or not exe.exists():
            return False

        try:
            self._proc = subprocess.Popen(
                [str(exe)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            # Read first line from stderr for ready confirmation
            first_line = self._proc.stderr.readline().decode("utf-8", errors="replace")
            info = json.loads(first_line)
            if "error" in info:
                self.stop()
                return False
        except Exception:
            self.stop()
            return False

        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def _reader_loop(self) -> None:
        chunk_bytes = 1600 * 4  # 100 ms of 16 kHz float32
        while self._running and self._proc and self._proc.stdout:
            try:
                raw = self._proc.stdout.read(chunk_bytes)
                if not raw:
                    break
                arr = np.frombuffer(raw, dtype=np.float32)
                if len(arr) == 0:
                    continue
                rms = np.sqrt(np.mean(arr ** 2)) + 1e-9
                self.level_db = float(20 * np.log10(rms))
                if not self.paused:
                    with self._lock:
                        self._chunks.append(arr.copy())
            except Exception:
                break

    def audio(self) -> np.ndarray:
        with self._lock:
            return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    def seconds(self) -> float:
        with self._lock:
            return sum(len(c) for c in self._chunks) / SAMPLE_RATE

    def stop(self) -> np.ndarray:
        self._running = False
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None
        return self.audio()

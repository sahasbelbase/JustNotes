"""Captures call and system audio (Zoom, Google Meet, Teams) at 16 kHz mono float32.

Uses the compiled call_audio ScreenCaptureKit helper binary.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..paths import app_data_dir
from .source import SAMPLE_RATE, AudioChunk


def get_call_audio_bin() -> Optional[Path]:
    if sys.platform != "darwin":
        return None

    # Check bundled app binary first (PyInstaller frozen app)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        candidates = [
            exe_dir.parent / "Frameworks" / "bin" / "call_audio",
            exe_dir.parent / "Frameworks" / "call_audio",
            exe_dir / "bin" / "call_audio",
            exe_dir / "call_audio",
            exe_dir / "_internal" / "bin" / "call_audio",
            exe_dir / "_internal" / "call_audio",
            Path(getattr(sys, "_MEIPASS", "")) / "bin" / "call_audio",
            Path(getattr(sys, "_MEIPASS", "")) / "call_audio",
        ]
        for c in candidates:
            if c.exists() and os.access(c, os.X_OK):
                return c

    bin_dir = app_data_dir() / "bin"
    bin_path = bin_dir / "call_audio"
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path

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

    def __init__(self, speaker: Optional[str] = None):
        self.speaker = speaker
        self._chunks: List[AudioChunk] = []
        self._total_samples = 0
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
            # Read first line from stderr with 2.0s timeout to prevent freezing GUI
            rlist, _, _ = select.select([self._proc.stderr], [], [], 2.0)
            if not rlist:
                self.stop()
                return False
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
                        start = self._total_samples / SAMPLE_RATE
                        self._total_samples += len(arr)
                        self._chunks.append(AudioChunk(samples=arr.copy(), start=start, speaker=self.speaker))
            except Exception:
                break

    def chunks(self) -> List[AudioChunk]:
        with self._lock:
            return list(self._chunks)

    def audio(self) -> np.ndarray:
        with self._lock:
            return np.concatenate([c.samples for c in self._chunks]) if self._chunks else np.zeros(0, np.float32)

    def seconds(self) -> float:
        with self._lock:
            return self._total_samples / SAMPLE_RATE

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


SystemAudioSource = CallAudioRecorder

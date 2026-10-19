"""The microphone, recorded at 16 kHz mono for the speech engines, with pause and a live level."""

from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np

SAMPLE_RATE = 16000


def input_devices() -> List[str]:
    import sounddevice as sd

    return [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]


class MicRecorder:
    def __init__(self, device: Optional[str] = None):
        self.device = device or None
        self._chunks: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = None
        self.paused = False
        self.level_db = -90.0

    def _callback(self, indata, frames, time_info, status) -> None:
        block = indata[:, 0].astype(np.float32, copy=True)
        self.level_db = float(20 * np.log10(np.sqrt(np.mean(block ** 2)) + 1e-9))
        if not self.paused:
            with self._lock:
                self._chunks.append(block)

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1600,
                                      device=self.device, callback=self._callback)
        self._stream.start()

    def audio(self) -> np.ndarray:
        """Everything recorded so far (paused stretches left out)."""
        with self._lock:
            return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    def seconds(self) -> float:
        with self._lock:
            return sum(len(c) for c in self._chunks) / SAMPLE_RATE

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return self.audio()

"""The microphone and optional online call audio, recorded at 16 kHz mono for the speech engines, with pause and a live level."""

from __future__ import annotations

import sys
import threading
from typing import List, Optional

import numpy as np

SAMPLE_RATE = 16000


def input_devices() -> List[str]:
    import sounddevice as sd

    return [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]


class MicRecorder:
    def __init__(self, device: Optional[str] = None, source: str = "room"):
        self.device = device or None
        self.source = source
        self._chunks: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = None
        self._call = None
        self._paused = False
        self.level_db = -90.0

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, val: bool) -> None:
        self._paused = val
        if self._call is not None:
            self._call.paused = val

    def _callback(self, indata, frames, time_info, status) -> None:
        block = indata[:, 0].astype(np.float32, copy=True)
        mic_db = float(20 * np.log10(np.sqrt(np.mean(block ** 2)) + 1e-9))
        call_db = self._call.level_db if self._call is not None else -90.0
        self.level_db = max(mic_db, call_db)
        if not self._paused:
            with self._lock:
                self._chunks.append(block)

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1600,
                                      device=self.device, callback=self._callback)
        self._stream.start()

        if self.source == "room_and_call":
            try:
                from .audio.call_recorder import CallAudioRecorder
                self._call = CallAudioRecorder()
                self._call.start()
            except Exception as e:
                print(f"[Recorder] Call audio helper error: {e}", file=sys.stderr)
                self._call = None

    def audio(self) -> np.ndarray:
        """Everything recorded so far (paused stretches left out)."""
        with self._lock:
            mic_data = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        if self._call is not None:
            call_data = self._call.audio()
            if len(call_data) > 0 and len(mic_data) > 0:
                length = max(len(mic_data), len(call_data))
                mixed = np.zeros(length, dtype=np.float32)
                mixed[:len(mic_data)] += mic_data
                mixed[:len(call_data)] += call_data
                return np.clip(mixed, -1.0, 1.0)
            elif len(call_data) > 0:
                return call_data
        return mic_data

    def seconds(self) -> float:
        with self._lock:
            mic_sec = sum(len(c) for c in self._chunks) / SAMPLE_RATE
        if self._call is not None:
            return max(mic_sec, self._call.seconds())
        return mic_sec

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._call is not None:
            self._call.stop()
        return self.audio()

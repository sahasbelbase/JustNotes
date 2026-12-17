"""The microphone and optional online call audio, recorded at 16 kHz mono for the speech engines, with pause and a live level."""

from __future__ import annotations

import sys
import threading
from typing import List, Optional

import numpy as np

from .audio.call_recorder import _recent_from_chunks
from .audio.source import SAMPLE_RATE, AudioChunk


def input_devices() -> List[str]:
    import sounddevice as sd

    return [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]


class MicSource:
    """Microphone implementation of AudioSource producing 16 kHz mono float32 AudioChunks."""

    def __init__(self, device: Optional[str] = None, speaker: Optional[str] = None):
        self.device = device or None
        self.speaker = speaker
        self._chunks: List[AudioChunk] = []
        self._total_samples = 0
        self._lock = threading.Lock()
        self._stream = None
        self.paused = False
        self.level_db = -90.0

    def _callback(self, indata, frames, time_info, status) -> None:
        block = indata[:, 0].astype(np.float32, copy=True)
        self.level_db = float(20 * np.log10(np.sqrt(np.mean(block ** 2)) + 1e-9))
        if not self.paused:
            with self._lock:
                start = self._total_samples / SAMPLE_RATE
                self._total_samples += len(block)
                self._chunks.append(AudioChunk(samples=block, start=start, speaker=self.speaker))

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=1600,
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    @property
    def is_mixed_stream(self) -> bool:
        return False

    def chunks(self) -> List[AudioChunk]:
        with self._lock:
            return list(self._chunks)

    def audio(self) -> np.ndarray:
        with self._lock:
            return np.concatenate([c.samples for c in self._chunks]) if self._chunks else np.zeros(0, np.float32)

    def recent_audio(self, seconds: float = 4.0) -> np.ndarray:
        """Return at most the last `seconds` of 16 kHz mono audio without concatenating from t=0."""
        return _recent_from_chunks(self._chunks, self._lock, seconds)

    def seconds(self) -> float:
        with self._lock:
            return self._total_samples / SAMPLE_RATE

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return self.audio()


class MicRecorder:
    """Room microphone and optional system/call audio implementing AudioSource."""

    def __init__(
        self,
        device: Optional[str] = None,
        source: str = "room",
        mic_speaker: Optional[str] = None,
        call_speaker: Optional[str] = None,
    ):
        self.device = device or None
        self.source = source
        self._mic = MicSource(device=self.device, speaker=mic_speaker)
        self._call_speaker = call_speaker
        self._call = None
        self._paused = False
        self._mic_seen = 0
        self._call_seen = 0
        self._combined_chunks: List[AudioChunk] = []
        self._chunk_lock = threading.Lock()

    @property
    def level_db(self) -> float:
        call_db = self._call.level_db if self._call is not None else -90.0
        return max(self._mic.level_db, call_db)

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, val: bool) -> None:
        self._paused = val
        self._mic.paused = val
        if self._call is not None:
            self._call.paused = val

    def _callback(self, indata, frames, time_info, status) -> None:
        self._mic._callback(indata, frames, time_info, status)

    def start(self) -> None:
        self._mic.start()
        if self.source == "room_and_call":
            try:
                from .audio.call_recorder import SystemAudioSource

                self._call = SystemAudioSource(speaker=self._call_speaker)
                if not self._call.start():
                    self._call = None
            except Exception as e:
                print(f"[Recorder] Call audio helper error: {e}", file=sys.stderr)
                self._call = None

    @property
    def is_mixed_stream(self) -> bool:
        return self._call is not None and not self._mic.speaker and not getattr(self._call, "speaker", None)

    def chunks(self) -> List[AudioChunk]:
        if self._call is None:
            return self._mic.chunks()
        # If either stream has an explicit speaker label, append new chunks from each stream in order.
        if self._mic.speaker or getattr(self._call, "speaker", None):
            with self._chunk_lock:
                mic_all = self._mic.chunks()
                if len(mic_all) > self._mic_seen:
                    self._combined_chunks.extend(mic_all[self._mic_seen :])
                    self._mic_seen = len(mic_all)
                call_all = self._call.chunks() if hasattr(self._call, "chunks") else []
                if len(call_all) > self._call_seen:
                    self._combined_chunks.extend(call_all[self._call_seen :])
                    self._call_seen = len(call_all)
                return list(self._combined_chunks)
        mixed = self.audio()
        return [AudioChunk(samples=mixed, start=0.0, speaker=None)] if len(mixed) else []

    def audio(self) -> np.ndarray:
        """Everything recorded so far (paused stretches left out)."""
        mic_data = self._mic.audio()
        if self._call is not None:
            call_data = self._call.audio()
            if len(call_data) > 0 and len(mic_data) > 0:
                length = max(len(mic_data), len(call_data))
                mixed = np.zeros(length, dtype=np.float32)
                mixed[: len(mic_data)] += mic_data
                mixed[: len(call_data)] += call_data
                return np.clip(mixed, -1.0, 1.0)
            elif len(call_data) > 0:
                return call_data
        return mic_data

    def recent_audio(self, seconds: float = 4.0) -> np.ndarray:
        """Return at most the last `seconds` of 16 kHz mono audio without concatenating from t=0."""
        mic_data = self._mic.recent_audio(seconds)
        if self._call is None:
            return mic_data
        target = max(0, int(round(seconds * SAMPLE_RATE)))
        if target == 0:
            return np.zeros(0, dtype=np.float32)
        if hasattr(self._call, "recent_audio"):
            call_data = self._call.recent_audio(seconds)
        else:
            call_all = self._call.audio()
            call_data = call_all[-target:] if len(call_all) > target else call_all
        if len(call_data) > 0 and len(mic_data) > 0:
            length = max(len(mic_data), len(call_data))
            mixed = np.zeros(length, dtype=np.float32)
            mixed[-len(mic_data) :] += mic_data
            mixed[-len(call_data) :] += call_data
            return np.clip(mixed, -1.0, 1.0)
        return call_data if len(call_data) > 0 else mic_data

    def seconds(self) -> float:
        mic_sec = self._mic.seconds()
        if self._call is not None:
            return max(mic_sec, self._call.seconds())
        return mic_sec

    def stop(self) -> np.ndarray:
        self._mic.stop()
        if self._call is not None:
            self._call.stop()
        return self.audio()

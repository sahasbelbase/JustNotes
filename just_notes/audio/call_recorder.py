"""Captures call and system audio (Zoom, Google Meet, Teams) at 16 kHz mono float32.

Uses the compiled call_audio ScreenCaptureKit helper binary on macOS and
PyAudioWPatch WASAPI loopback on Windows.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
from math import gcd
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


_call_audio_available_cached = False


def _clear_call_audio_available_cache() -> None:
    global _call_audio_available_cached
    _call_audio_available_cached = False


def is_call_audio_available() -> bool:
    global _call_audio_available_cached
    if _call_audio_available_cached:
        return True
    avail = False
    if sys.platform == "darwin":
        exe = get_call_audio_bin()
        avail = bool(exe and exe.exists())
    elif sys.platform == "win32":
        try:
            import pyaudiowpatch as pyaudio
        except Exception:
            return False
        try:
            pa = pyaudio.PyAudio()
            try:
                avail = bool(pa.get_default_wasapi_loopback())
            finally:
                pa.terminate()
        except Exception:
            return False
    if avail:
        _call_audio_available_cached = True
    return avail


is_call_audio_available.cache_clear = _clear_call_audio_available_cache


def _recent_from_chunks(chunks: List[AudioChunk], lock: threading.Lock, seconds: float) -> np.ndarray:
    """Return at most the last `seconds` of 16 kHz mono audio from chunks without concatenating from t=0."""
    target = max(0, int(round(seconds * SAMPLE_RATE)))
    if target == 0:
        return np.zeros(0, dtype=np.float32)
    with lock:
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        parts: List[np.ndarray] = []
        collected = 0
        for chunk in reversed(chunks):
            samples = chunk.samples
            need = target - collected
            if len(samples) >= need:
                parts.append(samples[-need:])
                collected += need
                break
            parts.append(samples)
            collected += len(samples)
        parts.reverse()
        return np.concatenate(parts) if len(parts) > 1 else parts[0].copy()


def _downmix_to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
    """Downmix interleaved multi-channel audio to 1-D float32 mono."""
    if channels <= 1:
        return np.asarray(samples, dtype=np.float32)
    usable = (len(samples) // channels) * channels
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    return samples[:usable].reshape(-1, channels).mean(axis=1, dtype=np.float32)


def _resample_to_16k(samples: np.ndarray, src_rate: int) -> np.ndarray:
    """Resample 1-D float32 mono audio from src_rate to SAMPLE_RATE (16000 Hz)."""
    if len(samples) == 0 or src_rate == SAMPLE_RATE:
        return np.asarray(samples, dtype=np.float32)
    if src_rate <= 0:
        return np.zeros(0, dtype=np.float32)

    g = gcd(SAMPLE_RATE, src_rate)
    up = SAMPLE_RATE // g
    down = src_rate // g
    if up <= 1000 and down <= 1000:
        try:
            from scipy.signal import resample_poly

            return resample_poly(samples, up, down, padtype="line").astype(np.float32, copy=False)
        except Exception:
            pass

    target_len = max(1, int(round(len(samples) * SAMPLE_RATE / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class CallAudioRecorder:
    """Streams and records online call / system audio at 16 kHz mono float32."""

    def __init__(self, speaker: Optional[str] = None):
        self.speaker = speaker
        self._chunks: List[AudioChunk] = []
        self._total_samples = 0
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._pa = None
        self._pa_stream = None
        self._running = False
        self.paused = False
        self.level_db = -90.0

    def start(self) -> bool:
        if sys.platform == "win32":
            return self._start_wasapi()
        return self._start_darwin()

    def _start_darwin(self) -> bool:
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

    def _start_wasapi(self) -> bool:
        try:
            import pyaudiowpatch as pyaudio
        except Exception:
            return False

        pa = None
        try:
            pa = pyaudio.PyAudio()
            loopback = pa.get_default_wasapi_loopback()
            if not loopback:
                pa.terminate()
                return False

            channels = max(1, int(loopback.get("maxInputChannels", 2) or 2))
            src_rate = int(round(float(loopback.get("defaultSampleRate", SAMPLE_RATE) or SAMPLE_RATE)))
            if src_rate <= 0:
                pa.terminate()
                return False
            device_index = int(loopback["index"])
            frames_per_buffer = max(1, int(round(src_rate * 0.1)))

            pa_float32 = getattr(pyaudio, "paFloat32", None)
            pa_int16 = getattr(pyaudio, "paInt16", None)
            pa_continue = getattr(pyaudio, "paContinue", 0)
            pa_complete = getattr(pyaudio, "paComplete", 1)

            formats_to_try = [fmt for fmt in (pa_float32, pa_int16) if fmt is not None]
            if not formats_to_try:
                pa.terminate()
                return False

            self._pa = pa
            self._running = True

            for fmt in formats_to_try:
                is_int16 = fmt == pa_int16 and fmt != pa_float32

                def _callback(in_data, frame_count, time_info, status, _is_int16=is_int16):
                    if not self._running:
                        return (None, pa_complete)
                    try:
                        self._process_wasapi_bytes(
                            in_data,
                            channels=channels,
                            src_rate=src_rate,
                            is_int16=_is_int16,
                        )
                    except Exception:
                        pass
                    return (None, pa_continue)

                stream = None
                try:
                    stream = pa.open(
                        format=fmt,
                        channels=channels,
                        rate=src_rate,
                        input=True,
                        input_device_index=device_index,
                        frames_per_buffer=frames_per_buffer,
                        stream_callback=_callback,
                    )
                    stream.start_stream()
                    self._pa_stream = stream
                    return True
                except Exception:
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass

            self._running = False
            self._pa = None
            pa.terminate()
            return False
        except Exception:
            self._running = False
            self._pa_stream = None
            self._pa = None
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass
            return False

    def _process_wasapi_bytes(
        self,
        raw: bytes,
        *,
        channels: int,
        src_rate: int,
        is_int16: bool = False,
    ) -> None:
        if not raw:
            return
        if is_int16:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.frombuffer(raw, dtype=np.float32)
        if len(arr) == 0:
            return
        mono = _downmix_to_mono(arr, channels)
        if len(mono) == 0:
            return
        resampled = _resample_to_16k(mono, src_rate)
        self._emit_mono_16k(resampled)

    def _emit_mono_16k(self, arr: np.ndarray) -> None:
        if len(arr) == 0:
            return
        arr = np.asarray(arr, dtype=np.float32)
        rms = np.sqrt(np.mean(arr ** 2)) + 1e-9
        self.level_db = float(20 * np.log10(rms))
        if not self.paused:
            with self._lock:
                start = self._total_samples / SAMPLE_RATE
                self._total_samples += len(arr)
                self._chunks.append(AudioChunk(samples=arr.copy(), start=start, speaker=self.speaker))

    def _reader_loop(self) -> None:
        chunk_bytes = 1600 * 4  # 100 ms of 16 kHz float32
        buf = bytearray()
        while self._running and self._proc and self._proc.stdout:
            try:
                raw = self._proc.stdout.read(chunk_bytes)
                if not raw:
                    break
                buf.extend(raw)
                aligned = (len(buf) // 4) * 4
                if aligned == 0:
                    continue
                aligned_bytes = bytes(buf[:aligned])
                del buf[:aligned]
                arr = np.frombuffer(aligned_bytes, dtype=np.float32)
                self._emit_mono_16k(arr)
            except Exception:
                break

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
        self._running = False
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None
        if self._thread is not None:
            try:
                self._thread.join(timeout=1.0)
            except Exception:
                pass
            self._thread = None
        if self._pa_stream is not None:
            try:
                self._pa_stream.stop_stream()
            except Exception:
                pass
            try:
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
        return self.audio()


SystemAudioSource = CallAudioRecorder

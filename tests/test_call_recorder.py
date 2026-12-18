"""Tests for CallAudioRecorder, Windows WASAPI loopback, and helper binary discovery."""

from __future__ import annotations

import builtins
import sys
import types

import numpy as np
import pytest

from just_notes.audio.call_recorder import (
    CallAudioRecorder,
    SystemAudioSource,
    _downmix_to_mono,
    _resample_to_16k,
    get_call_audio_bin,
    is_call_audio_available,
)
from just_notes.audio.source import SAMPLE_RATE


@pytest.fixture(autouse=True)
def _clear_availability_cache():
    is_call_audio_available.cache_clear()
    yield
    is_call_audio_available.cache_clear()


def _make_fake_pyaudiowpatch(
    *,
    loopback_device=None,
    loopback_exc=None,
    fail_float32=False,
    fail_all_open=False,
):
    """Build a minimal fake pyaudiowpatch module capturing open/stream/terminate calls."""
    state = {
        "open_calls": [],
        "started": False,
        "stopped": False,
        "closed": False,
        "terminated": False,
        "callback": None,
    }

    class FakeStream:
        def start_stream(self):
            state["started"] = True

        def stop_stream(self):
            state["stopped"] = True

        def close(self):
            state["closed"] = True

    class FakePyAudio:
        def get_default_wasapi_loopback(self):
            if loopback_exc is not None:
                raise loopback_exc
            return loopback_device

        def open(self, **kwargs):
            state["open_calls"].append(kwargs)
            if fail_all_open:
                raise OSError("cannot open stream")
            if fail_float32 and kwargs.get("format") == mod.paFloat32:
                raise ValueError("paFloat32 unsupported")
            state["callback"] = kwargs.get("stream_callback")
            return FakeStream()

        def terminate(self):
            state["terminated"] = True

    mod = types.ModuleType("pyaudiowpatch")
    mod.paFloat32 = 1
    mod.paInt16 = 8
    mod.paContinue = 0
    mod.paComplete = 2
    mod.PyAudio = FakePyAudio
    return mod, state


def test_call_audio_availability():
    avail = is_call_audio_available()
    assert isinstance(avail, bool)
    if avail and sys.platform == "darwin":  # macOS records calls with a helper program; Windows uses WASAPI, no helper
        bin_path = get_call_audio_bin()
        assert bin_path is not None
        assert bin_path.exists()


def test_call_audio_recorder_idle_lifecycle():
    rec = CallAudioRecorder()
    assert SystemAudioSource is CallAudioRecorder
    assert rec.paused is False
    assert len(rec.audio()) == 0
    assert rec.seconds() == 0.0
    rec.stop()
    assert rec._running is False


def test_win32_availability_with_and_without_pyaudiowpatch(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    # 1. Loopback device present -> True and terminates PyAudio handle
    fake_mod, state = _make_fake_pyaudiowpatch(
        loopback_device={"index": 3, "name": "Speakers (Loopback)", "maxInputChannels": 2, "defaultSampleRate": 48000.0}
    )
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_mod)
    is_call_audio_available.cache_clear()
    assert is_call_audio_available() is True
    assert state["terminated"] is True

    # 2. No loopback device -> False
    fake_none, state_none = _make_fake_pyaudiowpatch(loopback_device=None)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_none)
    is_call_audio_available.cache_clear()
    assert is_call_audio_available() is False
    assert state_none["terminated"] is True

    # 3. OSError probing WASAPI -> False
    fake_err, state_err = _make_fake_pyaudiowpatch(loopback_exc=OSError("no WASAPI"))
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_err)
    is_call_audio_available.cache_clear()
    assert is_call_audio_available() is False
    assert state_err["terminated"] is True

    # 4. pyaudiowpatch missing -> False
    monkeypatch.delitem(sys.modules, "pyaudiowpatch", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyaudiowpatch":
            raise ImportError("No module named 'pyaudiowpatch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    is_call_audio_available.cache_clear()
    assert is_call_audio_available() is False


def test_win32_wasapi_loopback_capture_downmix_resample_pause_and_stop(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    loopback = {
        "index": 7,
        "name": "Headphones (Realtek Audio) [Loopback]",
        "maxInputChannels": 2,
        "defaultSampleRate": 48000.0,
    }
    fake_mod, state = _make_fake_pyaudiowpatch(loopback_device=loopback)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_mod)

    rec = CallAudioRecorder(speaker="Remote")
    assert rec.start() is True
    assert rec._running is True
    assert state["started"] is True
    assert len(state["open_calls"]) == 1

    open_kw = state["open_calls"][0]
    assert open_kw["input"] is True
    assert open_kw["input_device_index"] == 7
    assert open_kw["channels"] == 2
    assert open_kw["rate"] == 48000
    assert open_kw["format"] == fake_mod.paFloat32
    assert open_kw["frames_per_buffer"] == 4800

    cb = state["callback"]
    assert cb is not None

    # 100 ms of 48 kHz stereo 440 Hz tone: L = 0.6 * sin, R = 0.2 * sin -> mono = 0.4 * sin
    t = np.arange(4800, dtype=np.float32) / 48000.0
    sine = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    stereo = np.empty((4800, 2), dtype=np.float32)
    stereo[:, 0] = 0.6 * sine
    stereo[:, 1] = 0.2 * sine
    raw_bytes = stereo.tobytes()

    _, flag = cb(raw_bytes, 4800, None, 0)
    assert flag == fake_mod.paContinue

    chunks = rec.chunks()
    assert len(chunks) == 1
    chunk0 = chunks[0]
    assert chunk0.speaker == "Remote"
    assert chunk0.start == pytest.approx(0.0)
    assert chunk0.samples.dtype == np.float32
    assert len(chunk0.samples) == 1600  # 48000 Hz -> 16000 Hz (100 ms = 1600 samples)

    expected_rms = 0.4 / np.sqrt(2.0)
    actual_rms = float(np.sqrt(np.mean(chunk0.samples ** 2)))
    assert actual_rms == pytest.approx(expected_rms, rel=0.02)
    assert rec.level_db == pytest.approx(20.0 * np.log10(actual_rms + 1e-9), abs=0.2)
    assert rec.seconds() == pytest.approx(0.1)

    # While paused: level_db still updates, but no chunks are appended
    rec.paused = True
    quiet_stereo = np.full((4800, 2), 0.05, dtype=np.float32)
    cb(quiet_stereo.tobytes(), 4800, None, 0)
    assert len(rec.chunks()) == 1
    assert rec.seconds() == pytest.approx(0.1)
    assert rec.level_db == pytest.approx(20.0 * np.log10(0.05 + 1e-9), abs=0.2)

    # Resume: next chunk starts at 0.1s
    rec.paused = False
    cb(raw_bytes, 4800, None, 0)
    chunks = rec.chunks()
    assert len(chunks) == 2
    assert chunks[1].start == pytest.approx(0.1)
    assert rec.seconds() == pytest.approx(0.2)

    # Stop cleans up stream + PyAudio and returns concatenated 16 kHz mono audio
    audio = rec.stop()
    assert rec._running is False
    assert state["stopped"] is True
    assert state["closed"] is True
    assert state["terminated"] is True
    assert audio.dtype == np.float32
    assert len(audio) == 3200

    # Callback invoked after stop signals paComplete and appends nothing
    _, post_stop_flag = cb(raw_bytes, 4800, None, 0)
    assert post_stop_flag == fake_mod.paComplete
    assert len(rec.chunks()) == 2


def test_win32_wasapi_int16_fallback_and_open_failure(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    loopback = {
        "index": 2,
        "name": "USB Audio [Loopback]",
        "maxInputChannels": 2,
        "defaultSampleRate": 48000.0,
    }

    # Fallback from paFloat32 -> paInt16
    fake_mod, state = _make_fake_pyaudiowpatch(loopback_device=loopback, fail_float32=True)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_mod)
    rec = CallAudioRecorder()
    assert rec.start() is True
    assert [c["format"] for c in state["open_calls"]] == [fake_mod.paFloat32, fake_mod.paInt16]

    pcm16 = (np.full((4800, 2), 0.25, dtype=np.float32) * 32768.0).astype(np.int16)
    state["callback"](pcm16.tobytes(), 4800, None, 0)
    audio = rec.stop()
    assert len(audio) == 1600
    assert float(np.mean(audio)) == pytest.approx(0.25, abs=0.01)

    # Failure when all open attempts fail -> cleans up and returns False
    fake_fail, fail_state = _make_fake_pyaudiowpatch(loopback_device=loopback, fail_all_open=True)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_fail)
    rec_fail = CallAudioRecorder()
    assert rec_fail.start() is False
    assert rec_fail._running is False
    assert fail_state["terminated"] is True


def test_downmix_and_resample_helpers():
    # 4-channel surround downmix
    quad = np.array([1.0, 0.0, 0.5, 0.5, -1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    mono = _downmix_to_mono(quad, 4)
    assert mono.dtype == np.float32
    assert np.allclose(mono, [0.5, 0.0])

    # Identity rate (16 kHz)
    same = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    assert np.allclose(_resample_to_16k(same, SAMPLE_RATE), same)

    # Linear interp fallback for prime/unusual sample rate
    unusual = np.ones(4801, dtype=np.float32) * 0.3
    out = _resample_to_16k(unusual, 48001)
    assert out.dtype == np.float32
    assert len(out) == 1600
    assert np.allclose(out, 0.3, atol=1e-5)


def test_is_call_audio_available_does_not_cache_false(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    is_call_audio_available.cache_clear()

    # Transiently unavailable (no loopback device) -> False
    fake_none, _ = _make_fake_pyaudiowpatch(loopback_device=None)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_none)
    assert is_call_audio_available() is False

    # Later becomes available WITHOUT calling cache_clear() -> True
    fake_ok, _ = _make_fake_pyaudiowpatch(
        loopback_device={"index": 1, "name": "Speakers", "maxInputChannels": 2, "defaultSampleRate": 48000.0}
    )
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_ok)
    assert is_call_audio_available() is True


def test_darwin_reader_loop_handles_partial_unaligned_reads():
    samples = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    raw = samples.tobytes()  # 16 bytes
    # Split into unaligned chunks: 5 bytes, 2 bytes, 4 bytes, 5 bytes, EOF
    pieces = [raw[:5], raw[5:7], raw[7:11], raw[11:], b""]

    class FakeStdout:
        def read(self, _n):
            return pieces.pop(0) if pieces else b""

    class FakeProc:
        stdout = FakeStdout()

    rec = CallAudioRecorder(speaker="Caller")
    rec._proc = FakeProc()
    rec._running = True
    rec._reader_loop()

    out = rec.audio()
    assert len(out) == 4
    assert np.allclose(out, samples)
    assert all(c.speaker == "Caller" for c in rec.chunks())


def test_stop_kills_hung_process_and_joins_thread_and_recent_audio():
    import subprocess

    events = {"terminated": False, "killed": False, "joined_timeout": None, "wait_calls": 0}

    class FakeStdin:
        def close(self):
            pass

    class HungProc:
        stdin = FakeStdin()

        def terminate(self):
            events["terminated"] = True

        def wait(self, timeout=None):
            events["wait_calls"] += 1
            if events["wait_calls"] == 1:
                raise subprocess.TimeoutExpired(cmd="call_audio", timeout=timeout)

        def kill(self):
            events["killed"] = True

    class FakeThread:
        def join(self, timeout=None):
            events["joined_timeout"] = timeout

    rec = CallAudioRecorder()
    rec._proc = HungProc()
    rec._thread = FakeThread()
    rec._emit_mono_16k(np.full(16000, 0.2, dtype=np.float32))
    rec._emit_mono_16k(np.full(16000, 0.5, dtype=np.float32))

    recent = rec.recent_audio(0.5)
    assert len(recent) == 8000
    assert np.allclose(recent, 0.5)

    audio = rec.stop()
    assert len(audio) == 32000
    assert events["terminated"] is True
    assert events["killed"] is True
    assert events["joined_timeout"] == 1.0
    assert rec._proc is None
    assert rec._thread is None

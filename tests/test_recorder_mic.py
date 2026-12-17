"""The microphone recorder keeps what was heard, minus paused stretches."""

from __future__ import annotations

import numpy as np

from just_notes.audio.source import AudioSource
from just_notes.recorder import MicRecorder, MicSource


def test_paused_audio_is_left_out_and_the_level_follows_the_sound():
    mic = MicRecorder()
    assert isinstance(mic, AudioSource)
    loud = np.full((1600, 1), 0.1, np.float32)
    mic._callback(loud, 1600, None, None)
    mic.paused = True
    mic._callback(loud * 5, 1600, None, None)
    mic.paused = False
    mic._callback(loud, 1600, None, None)
    assert len(mic.audio()) == 3200 and mic.seconds() == 0.2
    assert -21 < mic.level_db < -19  # 0.1 is -20 dBFS


def test_mic_recorder_level_db_updates_from_mic_source_and_call_source():
    mic = MicRecorder()
    assert mic.level_db == -90.0

    # Simulate sounddevice invoking self._mic._callback directly (production path)
    block = np.full((1600, 1), 0.1, np.float32)
    mic._mic._callback(block, 1600, None, None)
    assert -21 < mic.level_db < -19

    # Call source louder than mic -> level_db tracks max(mic, call)
    class LoudCall:
        level_db = -6.0

    mic._call = LoudCall()
    assert mic.level_db == -6.0


def test_mic_source_is_mixed_stream_is_false():
    src = MicSource()
    assert src.is_mixed_stream is False


def test_mic_recorder_start_clears_call_when_call_start_returns_false(monkeypatch):
    mic = MicRecorder(source="room_and_call")
    monkeypatch.setattr(mic._mic, "start", lambda: None)

    class FailingCall:
        def __init__(self, speaker=None):
            self.speaker = speaker

        def start(self):
            return False

    import just_notes.audio.call_recorder as call_mod

    monkeypatch.setattr(call_mod, "SystemAudioSource", FailingCall)
    mic.start()
    assert mic._call is None
    assert mic.is_mixed_stream is False


def test_recent_audio_on_mic_source_and_mic_recorder():
    src = MicSource()
    assert len(src.recent_audio(2.0)) == 0
    assert len(src.recent_audio(0.0)) == 0

    for val in (0.1, 0.2, 0.3, 0.4):
        src._callback(np.full((16000, 1), val, np.float32), 16000, None, None)

    tail = src.recent_audio(1.5)
    assert tail.dtype == np.float32
    assert len(tail) == 24000
    assert np.allclose(tail[:8000], 0.3)
    assert np.allclose(tail[8000:], 0.4)

    rec = MicRecorder(source="room_and_call")

    class MockCall:
        paused = False
        level_db = -20.0

        def recent_audio(self, seconds: float = 4.0):
            return np.full(int(round(seconds * 16000)), 0.25, dtype=np.float32)

    rec._mic._callback(np.full((32000, 1), 0.1, np.float32), 32000, None, None)
    rec._call = MockCall()

    mixed_recent = rec.recent_audio(1.0)
    assert len(mixed_recent) == 16000
    assert np.allclose(mixed_recent, 0.35, atol=1e-5)


def test_recorder_mixes_mic_and_call_audio():
    mic = MicRecorder(source="room_and_call")

    class MockCall:
        def __init__(self):
            self.paused = False
            self.level_db = -25.0

        def audio(self):
            return np.full(1600, 0.2, dtype=np.float32)

        def seconds(self):
            return 0.1

        def stop(self):
            return self.audio()

    mic._call = MockCall()
    mic_block = np.full((1600, 1), 0.1, np.float32)
    mic._callback(mic_block, 1600, None, None)

    combined = mic.audio()
    assert len(combined) == 1600
    assert np.allclose(combined, 0.3, atol=1e-5)
    assert mic.seconds() == 0.1

    # Pause propagates to call recorder
    mic.paused = True
    assert mic._call.paused is True

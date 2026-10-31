"""Tests for CallAudioRecorder and helper binary discovery."""

from just_notes.audio.call_recorder import (
    CallAudioRecorder,
    get_call_audio_bin,
    is_call_audio_available,
)


def test_call_audio_availability():
    avail = is_call_audio_available()
    assert isinstance(avail, bool)
    if avail:
        bin_path = get_call_audio_bin()
        assert bin_path is not None
        assert bin_path.exists()


def test_call_audio_recorder_idle_lifecycle():
    rec = CallAudioRecorder()
    assert rec.paused is False
    assert len(rec.audio()) == 0
    assert rec.seconds() == 0.0
    rec.stop()
    assert rec._running is False

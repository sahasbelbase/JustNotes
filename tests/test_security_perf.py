"""Regression tests for security hardening and performance optimizations."""

import numpy as np
import pytest

from just_notes.audio.diarize import SAMPLE_RATE, diarize_audio
from just_notes.audio.kaggle_controller import poll_channel_for_url
from just_notes.audio.source import AudioChunk
from just_notes.audio.voice_cloner import generate_remote, normalize_server_url
from just_notes.audio.voice_profile import VoiceProfile
from just_notes.live import LiveTranscriber, Speakers
from just_notes.notes.cloud import OpenAINotesModel


def test_cloud_notes_requires_https_for_non_loopback():
    with pytest.raises(ValueError, match="HTTPS"):
        OpenAINotesModel(api_key="sk-test", api_base="http://api.example.com/v1")

    local = OpenAINotesModel(api_key="sk-test", api_base="http://127.0.0.1:11434/v1/")
    assert local.api_base == "http://127.0.0.1:11434/v1"

    local_host = OpenAINotesModel(api_key="sk-test", api_base="http://localhost:8000/v1")
    assert local_host.api_base == "http://localhost:8000/v1"


def test_voice_cloner_requires_https_for_non_loopback():
    with pytest.raises(ValueError, match="HTTPS"):
        normalize_server_url("http://remote.example.com")

    with pytest.raises(ValueError, match="Invalid"):
        normalize_server_url("ftp://remote.example.com")

    assert normalize_server_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    res = generate_remote("http://remote.example.com", "hello")
    assert res.audio is None and "HTTPS" in (res.error or "")


def test_kaggle_channel_rejects_path_traversal():
    with pytest.raises(ValueError, match="Invalid"):
        poll_channel_for_url(channel="../evil", timeout_s=0.1)


def test_voice_profile_clip_path_blocks_traversal(tmp_path, monkeypatch):
    vp_dir = tmp_path / "voice_profile"
    jt_dir = tmp_path / "jt_voice_profile"
    clips_dir = vp_dir / "clips"
    clips_dir.mkdir(parents=True)
    jt_dir.mkdir(parents=True)
    secret = tmp_path / "secret.wav"
    secret.write_bytes(b"RIFF")
    valid = clips_dir / "en.wav"
    valid.write_bytes(b"RIFF")

    monkeypatch.setattr("just_notes.audio.voice_profile.voice_profile_dir", lambda: vp_dir)
    monkeypatch.setattr("just_notes.audio.voice_profile.just_talk_voice_profile_dir", lambda: jt_dir)

    prof = VoiceProfile(
        clips={
            "en": "clips/en.wav",
            "traversal": "../secret.wav",
            "abs": str(secret),
        }
    )
    assert prof.clip_path("en") == valid.resolve()
    assert prof.clip_path("traversal") is None
    assert prof.clip_path("abs") is None


def test_diarizer_and_speakers_reuse_segment_embedding_without_duplicate_campp_pass():
    class CountingRecognizer:
        def __init__(self):
            self.calls = 0

        def extract_embedding(self, audio):
            self.calls += 1
            e = np.zeros(8, dtype=np.float32)
            idx = int(round(float(np.mean(audio)) * 10)) % 8
            e[idx] = 1.0
            return e

    v1 = np.zeros(8, dtype=np.float32)
    v1[1] = 1.0
    v2 = np.zeros(8, dtype=np.float32)
    v2[2] = 1.0
    enrolled = {"Alice": v1, "Bob": v2}

    # Short 1.1s segment (< sub_win + sub_hop = 1.2s) triggers whole-segment overlap check only.
    seg = np.full(int(1.1 * SAMPLE_RATE), 0.1, dtype=np.float32)

    rec1 = CountingRecognizer()
    sp = Speakers(rec1, enrolled_profiles=enrolled)
    assert sp.assign(seg) == "Alice"
    assert rec1.calls == 1

    rec2 = CountingRecognizer()
    segs = diarize_audio(seg, rec2, enrolled_profiles=enrolled)
    assert len(segs) == 1 and segs[0].speaker == "Alice"
    assert rec2.calls == 1


def test_live_transcriber_incremental_chunks_match_full_audio():
    class StubEnglish:
        def transcribe(self, audio, language="en", confidences=None):
            if confidences is not None:
                confidences.extend([0.95, 0.95])
            return "hello world"

    speech = np.full(int(2.0 * SAMPLE_RATE), 0.1, dtype=np.float32)
    pause = np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32)
    full = np.concatenate([speech, pause, speech])

    live = LiveTranscriber(english=StubEnglish(), language="en")
    step = SAMPLE_RATE // 2
    for offset in range(0, len(full), step):
        live.feed_chunk(AudioChunk(samples=full[offset : offset + step], start=offset / SAMPLE_RATE))

    lines = live.finish_chunks()
    assert len(lines) >= 1
    assert all(l.text == "hello world" for l in lines)

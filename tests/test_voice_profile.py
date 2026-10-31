"""Tests for 3-clip VoiceProfile enrollment, click trimming, and CAM++ profile storage."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from just_notes.audio.voice_profile import (
    ENROLLMENT_PHRASES,
    VoiceProfile,
    build_voice_profile,
    clean_take_audio,
    write_take_wav,
)


def test_clean_take_audio_trims_silence_and_fades():
    sr = 16000
    # 0.5s silence + 1.5s sine tone + 0.5s silence
    t = np.arange(int(sr * 1.5)) / sr
    tone = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    raw = np.concatenate([silence, tone, silence])

    cleaned = clean_take_audio(raw, sr=sr, fade_ms=40)
    assert len(cleaned) < len(raw)
    assert len(cleaned) >= int(sr * 1.4)  # Kept the tone
    # Fade at start and end
    assert abs(cleaned[0]) < 1e-4
    assert abs(cleaned[-1]) < 1e-4


def test_clean_take_audio_handles_edge_cases():
    sr = 16000
    assert len(clean_take_audio(np.zeros(0, dtype=np.float32))) == 0
    assert len(clean_take_audio(np.zeros(100, dtype=np.float32))) == 100
    all_silence = np.zeros(sr * 2, dtype=np.float32)
    assert len(clean_take_audio(all_silence, sr=sr)) == len(all_silence)


def test_voice_profile_save_load_delete(tmp_path):
    emb = [float(x) for x in np.random.randn(512)]
    p = VoiceProfile(
        name="Sahas",
        consistency=0.88,
        embedding=emb,
        clips={"en": "clips/en.wav", "ne": "clips/ne.wav", "mixed": "clips/mixed.wav"},
    )
    p.save(tmp_path)

    loaded = VoiceProfile.load(tmp_path)
    assert loaded is not None
    assert loaded.name == "Sahas"
    assert loaded.consistency == 0.88
    assert len(loaded.embedding) == 512
    assert loaded.embedding_array is not None
    assert abs(np.linalg.norm(loaded.embedding_array) - 1.0) < 1e-5

    VoiceProfile.delete(tmp_path)
    assert VoiceProfile.load(tmp_path) is None


def test_build_voice_profile_success(tmp_path):
    sr = 16000
    t = np.arange(int(sr * 2.0)) / sr
    audio = (0.2 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)
    takes = {phrase["id"]: audio.copy() for phrase in ENROLLMENT_PHRASES}

    # Mock recognizer returning consistent unit embeddings
    mock_recognizer = MagicMock()
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    mock_recognizer.extract_embedding.return_value = v

    profile, err = build_voice_profile("Me", takes, mock_recognizer, base_dir=tmp_path)
    assert err == ""
    assert profile is not None
    assert profile.name == "Me"
    assert profile.consistency == 1.0
    for pid in ("en", "ne", "mixed"):
        assert (tmp_path / "clips" / f"{pid}.wav").exists()


def test_build_voice_profile_rejects_inconsistent_takes(tmp_path):
    sr = 16000
    audio = np.ones(int(sr * 2.0), dtype=np.float32) * 0.1
    takes = {phrase["id"]: audio.copy() for phrase in ENROLLMENT_PHRASES}

    mock_recognizer = MagicMock()
    # 3 orthogonal embeddings (pairwise cosine = 0.0)
    v1, v2, v3 = np.zeros(512, dtype=np.float32), np.zeros(512, dtype=np.float32), np.zeros(512, dtype=np.float32)
    v1[0], v2[1], v3[2] = 1.0, 1.0, 1.0
    mock_recognizer.extract_embedding.side_effect = [v1, v2, v3]

    profile, err = build_voice_profile("Me", takes, mock_recognizer, base_dir=tmp_path)
    assert profile is None
    assert "did not sound alike" in err

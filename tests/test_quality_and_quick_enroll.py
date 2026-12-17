"""Tests for live audio quality warnings and quick-enroll session speaker registration."""

import numpy as np

from just_notes.app.voice_enroll_dialog import extract_quick_enroll_embedding
from just_notes.audio.quality import SAMPLE_RATE, assess_audio_quality
from just_notes.live import Speakers


class _StubRec:
    def extract_embedding(self, audio):
        e = np.zeros(8, dtype=np.float32)
        e[3] = 1.0
        return e


def test_audio_quality_flags_quiet_noisy_and_clipping():
    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    # Too quiet (-55 dBFS)
    quiet = (0.0018 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    q_quiet = assess_audio_quality(quiet)
    assert q_quiet.status == "quiet" and "closer" in q_quiet.message.lower()

    # Too noisy (constant loud white noise, low SNR)
    rng = np.random.default_rng(42)
    noisy = rng.normal(0.0, 0.08, SAMPLE_RATE * 2).astype(np.float32)
    q_noisy = assess_audio_quality(noisy)
    assert q_noisy.status == "noisy" and "noise" in q_noisy.message.lower()

    # Clipping
    clip = np.full(SAMPLE_RATE * 2, 0.99, dtype=np.float32)
    assert assess_audio_quality(clip).status == "clipping"

    # Clean speech-like pauses + voiced bursts
    good = np.concatenate([
        np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32),
        (0.15 * np.sin(2 * np.pi * 200 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32),
        np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32),
    ])
    assert assess_audio_quality(good).status == "ok"


def test_quick_enroll_extracts_embedding_and_links_speaker_in_session():
    rec = _StubRec()
    turn = np.full(SAMPLE_RATE * 3, 0.12, dtype=np.float32)
    emb = extract_quick_enroll_embedding(turn, rec)
    assert emb is not None

    sp = Speakers(rec, enrolled_profiles={"Existing": np.eye(8, dtype=np.float32)[0]})
    sp.add_enrolled("Prabhav", emb)
    assert sp.assign(turn) == "Prabhav"

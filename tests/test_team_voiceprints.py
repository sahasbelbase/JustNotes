"""Tests for multi-speaker team voiceprints and strict 'Unknown speaker' fallback."""

import numpy as np

from just_notes.audio.voice_profile import (
    SAMPLE_RATE,
    delete_team_voiceprint,
    list_team_voiceprints,
    load_team_voiceprints,
    match_voiceprint,
    save_team_voiceprint,
)
from just_notes.live import Speakers
from just_notes.notes.summarize import speaker_display_name


class _StubRecognizer:
    def extract_embedding(self, audio):
        e = np.zeros(16, dtype=np.float32)
        idx = int(round(float(audio[0]) * 10)) % 16
        e[idx] = 1.0
        return e


def _clip(voice_idx: int, secs: float = 15.0) -> np.ndarray:
    a = np.full(int(secs * SAMPLE_RATE), 0.1, dtype=np.float32)
    a[0] = voice_idx / 10.0
    return a


def test_team_voiceprint_save_list_load_delete(tmp_path):
    rec = _StubRecognizer()
    tv, err = save_team_voiceprint("Prabhav", _clip(1, 15.0), recognizer=rec, base_dir=tmp_path)
    assert err == "" and tv is not None and tv.name == "Prabhav"

    tv2, err2 = save_team_voiceprint("Sita", _clip(2, 15.0), recognizer=rec, base_dir=tmp_path)
    assert err2 == "" and tv2 is not None

    listed = list_team_voiceprints(base_dir=tmp_path)
    assert [x.name for x in listed] == ["Prabhav", "Sita"]

    loaded = load_team_voiceprints(base_dir=tmp_path, include_primary=False)
    assert set(loaded) == {"Prabhav", "Sita"}

    assert delete_team_voiceprint("Prabhav", base_dir=tmp_path) is True
    assert [x.name for x in list_team_voiceprints(base_dir=tmp_path)] == ["Sita"]


def test_match_voiceprint_never_guesses_below_threshold():
    v1 = np.zeros(16, dtype=np.float32)
    v1[1] = 1.0
    v2 = np.zeros(16, dtype=np.float32)
    v2[2] = 1.0
    profiles = {"Prabhav": v1, "Sita": v2}

    # Confident match
    name, score = match_voiceprint(v1, profiles, threshold=0.62)
    assert name == "Prabhav" and score >= 0.99

    # Weak / unrelated voice: must return None (never guess closest)
    unknown = np.zeros(16, dtype=np.float32)
    unknown[1] = 0.4
    unknown[5] = 0.9165
    name2, _ = match_voiceprint(unknown, profiles, threshold=0.62)
    assert name2 is None


def test_speakers_with_team_voiceprints_labels_unknown_separately():
    rec = _StubRecognizer()
    v1 = np.zeros(16, dtype=np.float32)
    v1[1] = 1.0
    sp = Speakers(rec, enrolled_profiles={"Prabhav": v1}, match_threshold=0.62)

    assert sp.assign(_clip(1, 2.0)) == "Prabhav"
    u1 = sp.assign(_clip(4, 2.0))
    u2 = sp.assign(_clip(7, 2.0))
    assert u1 == "U1" and u2 == "U2"
    assert speaker_display_name(u1, {}) == "Unknown speaker"
    assert speaker_display_name(u2, {}) == "Unknown speaker"

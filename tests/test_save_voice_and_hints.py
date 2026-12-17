"""Tests for one-click label correction + voiceprint saving and participant name hints in prompts."""

import numpy as np

from just_notes import pipeline
from just_notes.audio.voice_profile import SAMPLE_RATE, extract_speaker_embedding_from_note, load_team_voiceprints, save_team_voiceprint, write_take_wav
from just_notes.notes.summarize import CallStats, SYSTEM, with_speaker_hints
from just_notes.settings import Settings


class _FakeRec:
    def extract_embedding(self, audio):
        e = np.zeros(8, dtype=np.float32)
        e[4] = 1.0
        return e


def test_extract_and_save_corrected_speaker_voiceprint(tmp_path):
    wav_path = tmp_path / "meeting.wav"
    audio = np.full(SAMPLE_RATE * 5, 0.1, dtype=np.float32)
    write_take_wav(wav_path, audio, sr=SAMPLE_RATE)

    transcript = [
        {"speaker": "U1", "start": 0.0, "end": 2.0, "text": "Hi", "lang": "en"},
        {"speaker": "U2", "start": 2.0, "end": 3.5, "text": "Hello", "lang": "en"},
        {"speaker": "U1", "start": 3.5, "end": 5.0, "text": "Agreed", "lang": "en"},
    ]
    emb = extract_speaker_embedding_from_note(wav_path, transcript, "U1", recognizer=_FakeRec())
    assert emb is not None and abs(float(np.linalg.norm(emb)) - 1.0) < 1e-5

    tv, err = save_team_voiceprint("Prabhav", emb, base_dir=tmp_path / "profiles", source="corrected")
    assert err == "" and tv is not None
    loaded = load_team_voiceprints(base_dir=tmp_path / "profiles", include_primary=False)
    assert "Prabhav" in loaded


def test_speaker_name_hints_added_to_notes_prompt(tmp_path, monkeypatch):
    p = with_speaker_hints(SYSTEM, ["Prabhav", "Sita"])
    assert "Prabhav" in p and "Sita" in p
    assert "never guess or invent an owner" in p.lower()

    seen_systems = []

    class FakeLocal:
        def __init__(self, path):
            self.path = path

        def notes(self, system, user, max_tokens=1500):
            seen_systems.append(system)
            return {"summary": "Ok.", "decisions": [], "action_items": [], "key_points": []}, CallStats(calls=1), "{}"

    monkeypatch.setattr(pipeline, "NotesModel", FakeLocal)
    monkeypatch.setattr(pipeline, "load_team_voiceprints", lambda: {"Prabhav": np.ones(8, dtype=np.float32)})
    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"x")

    writer = pipeline.NotesWriter()
    writer.write(model_path, [{"speaker": "U1", "start": 0.0, "end": 2.0, "text": "Prabhav, can you check this?", "lang": "en"}], settings=Settings())
    assert seen_systems and "Prabhav" in seen_systems[0]

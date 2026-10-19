"""After Stop: the note is saved first, then the notes are added (or the failure is kept)."""

import json

import numpy as np

from just_notes import pipeline
from just_notes.live import Line
from just_notes.notes.summarize import NotesError
from just_notes.settings import Settings
from just_notes.store import Store

NOTES = {"summary": "We met.", "key_points": [], "decisions": [], "action_items": []}


class Writer:
    def __init__(self, fail=False):
        self.fail, self.seen = fail, None

    def write(self, path, transcript):
        self.seen = transcript
        if self.fail:
            raise NotesError("never finished")
        return NOTES, path.name


def _setup(tmp_path, monkeypatch):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(pipeline, "notes_model_path", lambda settings: model)
    return Store(tmp_path / "n.sqlite")


def test_transcript_audio_and_notes_are_saved(tmp_path, monkeypatch):
    store = _setup(tmp_path, monkeypatch)
    note_id = store.add("Sync", status="recording")
    lines = [Line(0, 2, "Hello", "en", "S1"), Line(2.5, 4, "नमस्ते", "ne", "S2")]
    writer = Writer()
    pipeline.finish_recording(store, note_id, np.zeros(16000 * 5, np.float32), lines, Settings(), writer)
    note = store.get(note_id)
    assert note["status"] == "ready" and note["notes"] == NOTES and note["notes_model"] == "m.gguf"
    assert note["languages"] == ["en", "ne"] and note["speakers"] == {"S1": "", "S2": ""} and note["duration"] == 5.0
    assert note["audio"].endswith(f"{note_id}.wav") and writer.seen == note["transcript"]


def test_a_failed_model_keeps_the_transcript_and_says_so(tmp_path, monkeypatch):
    store = _setup(tmp_path, monkeypatch)
    note_id = store.add("Sync", status="recording")
    pipeline.finish_recording(store, note_id, np.zeros(16000, np.float32), [Line(0, 1, "Hi", "en", "S1")],
                              Settings(keep_audio="never"), Writer(fail=True))
    note = store.get(note_id)
    assert note["status"] == "failed" and note["notes"] is None and note["transcript"][0]["text"] == "Hi"
    assert note["audio"] is None


def test_settings_survive_a_missing_or_old_file(tmp_path):
    path = tmp_path / "settings.json"
    assert Settings.load(path) == Settings()
    path.write_text(json.dumps({"language": "ne", "retired_option": 1}))
    assert Settings.load(path).language == "ne"
    s = Settings(cloud_ai=False, keep_audio="never")
    s.save(path)
    assert Settings.load(path) == s

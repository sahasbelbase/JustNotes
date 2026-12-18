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
    assert [t["text"] for t in note["transcript"]] == ["Hello", "नमस्ते"]  # stretch by stretch, as heard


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


def test_nepali_is_translated_in_whole_sentences_of_at_most_40_words():
    text = "पहिलो वाक्य यहाँ छ। दोस्रो वाक्य पनि छ? " + " ".join(["शब्द"] * 90) + "।"
    runs = pipeline.sentence_runs(text)
    assert runs[0] == "पहिलो वाक्य यहाँ छ। दोस्रो वाक्य पनि छ?"
    assert all(len(r.split()) <= 40 for r in runs) and sum(len(r.split()) for r in runs) == len(text.split())


def test_only_turns_with_nepali_go_to_the_translator():
    class Translator:
        def __init__(self):
            self.seen = []

        def run(self, task, text):
            self.seen.append(text)
            return ("Ram updates the docs by Monday.", True, "") if "रामले" in text else ("", False, "rejected")

    writer = pipeline.NotesWriter()
    writer._translator = Translator()
    turns = [{"speaker": "S1", "start": 0, "text": "Let's start.", "lang": "en"},
             {"speaker": "S2", "start": 5, "text": "रामले मन्डेसम्म डकुमेन्टेसन अपडेट गर्ने।", "lang": "ne"},
             {"speaker": "S1", "start": 9, "text": "ढोका बन्द गर्न नबिर्सिनू।", "lang": "ne"}]
    english = writer.english(turns)
    assert [t["text"] for t in english] == ["Let's start.", "Ram updates the docs by Monday.", "ढोका बन्द गर्न नबिर्सिनू।"]
    assert writer._translator.seen == ["रामले मन्डेसम्म डकुमेन्टेसन अपडेट गर्ने।", "ढोका बन्द गर्न नबिर्सिनू।"]


def test_notes_model_path_apple_intelligence(monkeypatch):
    monkeypatch.setattr(pipeline, "is_apple_fm_available", lambda: True)
    s = Settings(notes_model=pipeline.APPLE_MODEL_NAME)
    assert pipeline.notes_model_path(s) == pipeline.Path(pipeline.APPLE_MODEL_NAME)

    # When no GGUF is available and model is default (""), it falls back to Apple Intelligence
    monkeypatch.setattr(pipeline, "model_home", lambda rel: pipeline.Path("/nonexistent"))
    s_default = Settings(notes_model="")
    assert pipeline.notes_model_path(s_default) == pipeline.Path(pipeline.APPLE_MODEL_NAME)


def test_rewrite_notes_sends_renamed_speakers_to_model(tmp_path, monkeypatch):
    store = _setup(tmp_path, monkeypatch)
    nid = store.add(
        "Team Sync",
        speakers={"S1": "Sahas", "S2": "Sita"},
        transcript=[
            {"speaker": "S1", "start": 0.0, "end": 2.0, "text": "Who handles Graph API?", "lang": "en"},
            {"speaker": "S2", "start": 2.5, "end": 5.0, "text": "I will do it.", "lang": "en"},
        ],
    )
    writer = Writer()
    pipeline.rewrite_notes(store, nid, Settings(), writer)
    assert [t["speaker"] for t in writer.seen] == ["Sahas", "Sita"]
    # Original transcript stored in SQLite retains original speaker keys for re-renaming
    assert [t["speaker"] for t in store.get(nid)["transcript"]] == ["S1", "S2"]



def test_no_notes_model_is_not_a_failure(tmp_path, monkeypatch):
    """Windows has no built-in notes model: the meeting is a ready transcript waiting for note writing, not "failed"."""
    store = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "_has_notes_backend", lambda settings, path: False)
    note_id = store.add("Sync", status="recording")
    said = []
    pipeline.finish_recording(store, note_id, np.zeros(16000, np.float32), [Line(0, 1, "Hi", "en", "S1")],
                              Settings(keep_audio="never"), Writer(), progress=said.append)
    note = store.get(note_id)
    assert note["status"] == "needs_model" and note["transcript"][0]["text"] == "Hi" and note["notes"] is None
    assert said and "Settings" in said[0] and "Mac" not in said[0]

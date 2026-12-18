"""Tests for Cloud LLM (OpenAI-compatible) notes, owner-only API key storage, and local Qwen fallback."""

import json
import os
import stat
from unittest.mock import patch

from just_notes import pipeline
from just_notes.notes.cloud import OpenAINotesModel
from just_notes.notes.summarize import NotesError
from just_notes.settings import Settings, load_cloud_api_key, save_cloud_api_key


def test_cloud_ai_is_off_by_default():
    assert Settings().cloud_ai is False


def test_api_key_stored_with_owner_only_permissions(tmp_path):
    key_file = tmp_path / "cloud_api_key"
    save_cloud_api_key("sk-test-secret-123", path=key_file)
    assert load_cloud_api_key(path=key_file) == "sk-test-secret-123"
    if os.name == "posix":
        mode = stat.S_IMODE(key_file.stat().st_mode)
        assert mode == 0o600

    save_cloud_api_key("", path=key_file)
    assert not key_file.exists()
    assert load_cloud_api_key(path=key_file) == ""


def test_cloud_writer_sends_whole_mixed_transcript_without_40_word_translator(tmp_path, monkeypatch):
    seen_prompts = []

    class FakeCloud:
        def __init__(self, api_key, model, api_base):
            self.api_key, self.model, self.api_base = api_key, model, api_base

        def notes(self, system, user, max_tokens=2500):
            seen_prompts.append((system, user))
            return {
                "summary": "Team reviewed Nepali and English updates.",
                "decisions": [{"text": "Ship v2 on Friday.", "at": "0:05"}],
                "action_items": [{"who": "Ram", "what": "Update Graph API", "when": "Friday", "at": "0:05"}],
                "key_points": [],
                "main_point": "Ship v2 on Friday.",
                "topics": [],
                "open_questions": [],
                "next_steps": [],
            }, pipeline.summarize.__globals__["CallStats"](calls=1), "{}"

    class FailIfLocalTranslatorCalled:
        def run(self, task, text):
            raise AssertionError("Local 40-word Qwen translator should not run when cloud LLM succeeds")

    monkeypatch.setattr(pipeline, "OpenAINotesModel", FakeCloud)
    writer = pipeline.NotesWriter()
    writer._translator = FailIfLocalTranslatorCalled()

    transcript = [
        {"speaker": "S1", "start": 0.0, "end": 4.0, "text": "हामीले यो feature सुरु गर्यौं।", "lang": "ne"},
        {"speaker": "S2", "start": 5.0, "end": 9.0, "text": "Ram updates Graph API by Friday.", "lang": "en"},
    ]
    settings = Settings(cloud_ai=True, cloud_model="gpt-4o", cloud_api_base="https://api.example.com/v1")
    notes, model_name = writer.write(None, transcript, settings=settings, api_key="sk-test")

    assert model_name == "gpt-4o"
    assert notes["decisions"][0]["text"] == "Ship v2 on Friday."
    # Whole transcript (both Nepali and English turns) was sent in one call
    assert any("हामीले यो feature सुरु गर्यौं।" in u and "Ram updates Graph API" in u for _, u in seen_prompts)


def test_cloud_failure_falls_back_to_local_qwen_and_local_model(tmp_path, monkeypatch):
    class FailingCloud:
        def __init__(self, api_key, model, api_base):
            pass

        def notes(self, system, user, max_tokens=2500):
            raise NotesError("offline")

    class FakeTranslator:
        def __init__(self):
            self.seen = []

        def run(self, task, text):
            self.seen.append(text)
            return "Ram updates docs by Monday.", True, ""

    class FakeLocalNotes:
        def __init__(self, path):
            self.path = path

        def notes(self, system, user, max_tokens=1500):
            return {
                "summary": "Local fallback worked.",
                "key_points": [],
                "decisions": [],
                "action_items": [],
                "main_point": "Local fallback.",
                "topics": [],
                "open_questions": [],
                "next_steps": [],
            }, pipeline.summarize.__globals__["CallStats"](calls=1), "{}"

    monkeypatch.setattr(pipeline, "OpenAINotesModel", FailingCloud)
    monkeypatch.setattr(pipeline, "NotesModel", FakeLocalNotes)

    local_path = tmp_path / "local.gguf"
    local_path.write_bytes(b"gguf")

    writer = pipeline.NotesWriter()
    writer._translator = FakeTranslator()

    transcript = [
        {"speaker": "S1", "start": 0.0, "end": 4.0, "text": "रामले मन्डेसम्म डकुमेन्टेसन अपडेट गर्ने।", "lang": "ne"},
    ]
    settings = Settings(cloud_ai=True, cloud_model="gpt-4o")
    notes, model_name = writer.write(local_path, transcript, settings=settings, api_key="sk-test")

    assert model_name == "local.gguf"
    assert notes["summary"] == "Local fallback worked."
    assert writer._translator.seen == ["रामले मन्डेसम्म डकुमेन्टेसन अपडेट गर्ने।"]


def test_openai_notes_model_parses_chat_completion_json():
    model = OpenAINotesModel(api_key="sk-123", model="gpt-4o-mini", api_base="https://api.openai.com/v1/")
    fake_resp = {
        "choices": [{"message": {"content": json.dumps({"summary": "Done.", "key_points": [], "decisions": [], "action_items": []})}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25},
    }
    with patch.object(model, "_post", return_value=fake_resp) as post:
        data, stats, _ = model.notes("sys", "user")
    assert data["summary"] == "Done."
    assert stats.prompt_tokens == 100 and stats.output_tokens == 25
    assert post.call_args[0][0]["model"] == "gpt-4o-mini"

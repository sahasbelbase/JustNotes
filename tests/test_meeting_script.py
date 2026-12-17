"""Tests for scripts/test_meeting.py comparison CLI."""

from just_notes import pipeline
from just_notes.notes.summarize import CallStats
from just_notes.store import Store
from scripts.test_meeting import build_report, main


def test_meeting_script_lists_and_prints_saved_meeting(tmp_path, capsys):
    db = tmp_path / "notes.sqlite"
    store = Store(db)
    nid = store.add(
        "Nepali Product Sync",
        duration=15.0,
        speakers={"S1": "Sahas", "S2": "Sita"},
        transcript=[
            {"speaker": "S1", "start": 0.0, "end": 4.0, "text": "हामी Wispr Flow र Graph API हेरौं।", "lang": "mixed"},
            {"speaker": "S2", "start": 5.0, "end": 9.0, "text": "Sita will update docs by Friday.", "lang": "en"},
        ],
        notes={
            "summary": "Reviewed Wispr Flow and Graph API.",
            "decisions": [{"text": "Use Graph API v2.", "at": "0:00"}],
            "action_items": [{"who": "Sita", "what": "Update docs", "when": "Friday", "at": "0:05"}],
            "open_questions": [],
            "key_points": [],
        },
        notes_model="gpt-4o-mini",
    )
    store.close()

    assert main(["--list", "--db", str(db)]) == 0
    listed = capsys.readouterr().out
    assert "Nepali Product Sync" in listed

    assert main([str(nid), "--db", str(db), "--saved-only"]) == 0
    report = capsys.readouterr().out
    assert "=== TRANSCRIPT ===" in report
    assert "[0:00] Sahas: हामी Wispr Flow र Graph API हेरौं।" in report
    assert "=== NOTES (model: gpt-4o-mini) ===" in report
    assert "- Sita: Update docs, by Friday (0:05)" in report


def test_meeting_script_runs_writer_with_glossary_on_json(tmp_path, monkeypatch):
    meeting_json = tmp_path / "sample.json"
    meeting_json.write_text(
        '{"id": "Sync1", "roles": {"A": "Ram"}, "turns": [{"speaker": "A", "start": 1.0, "text": "Graph API ready."}]}',
        encoding="utf-8",
    )

    class FakeWriter(pipeline.NotesWriter):
        def write(self, path, transcript, settings=None, api_key=None):
            assert transcript[0]["speaker"] == "Ram"
            assert settings.names_and_words == "Graph API"
            return {"summary": "Graph API is ready.", "decisions": [], "action_items": [], "key_points": []}, "fake-model"

    monkeypatch.setattr("scripts.test_meeting.notes_model_path", lambda s: tmp_path / "m.gguf")
    out = build_report(str(meeting_json), force_cloud=False, glossary="Graph API", writer=FakeWriter())
    assert "[0:01] Ram: Graph API ready." in out
    assert "Graph API is ready." in out
    assert "model: fake-model" in out

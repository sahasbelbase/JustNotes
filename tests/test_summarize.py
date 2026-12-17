"""Meeting notes helpers that don't need a model: transcript lines, chunks, Markdown export."""

from just_notes.notes import summarize as s


def test_transcript_lines_join_a_speakers_back_to_back_turns():
    turns = [{"speaker": "A", "start": 0, "text": "Okay."}, {"speaker": "A", "start": 2, "text": "Let's start."},
             {"speaker": "B", "start": 65, "text": "Sure."}, {"speaker": "A", "start": 70, "text": " "}]
    assert s.format_transcript(turns) == "[0:00] A: Okay. Let's start.\n[1:05] B: Sure."


def test_long_meetings_split_between_turns_every_ten_minutes():
    turns = [{"speaker": "A", "start": t, "text": "x"} for t in (0, 300, 599, 600, 1300)]
    assert [[t["start"] for t in c] for c in s.chunks(turns)] == [[0, 300, 599], [600], [1300]]


def test_markdown_export_names_unassigned_tasks_and_keeps_times():
    notes = {"summary": "We picked a date.", "key_points": [{"text": "Backend is done.", "at": "0:06"}], "decisions": [],
             "action_items": [{"who": "C", "what": "Test payments", "when": "Friday", "at": "0:21"},
                              {"who": "", "what": "Book a room", "when": "", "at": "0:30"}]}
    md = s.to_markdown(notes, "Launch")
    assert md.startswith("# Launch\n\n## Summary\n\nWe picked a date.\n")
    assert "- Backend is done. (0:06)" in md and "## Decisions" not in md
    assert "- C: Test payments, by Friday (0:21)" in md and "- Not assigned: Book a room (0:30)" in md


def test_answers_are_read_with_or_without_a_code_fence():
    assert s.read_answer('```json\n{"summary": "Hi", "key_points": []}\n```') == {"summary": "Hi", "key_points": []}
    assert s.read_answer("no json here") is None and s.read_answer('{"summary": "cut off') is None


def test_any_form_of_notes_becomes_the_one_shape_with_times():
    turns = [{"speaker": "A", "start": 5, "text": "We need a new launch date."},
             {"speaker": "B", "start": 70, "text": "Payments are not tested on real devices."},
             {"speaker": "A", "start": 130, "text": "Sita will test payments by Friday."}]
    data = {"summary": "Launch talk.",
            "key_points": ["Payments are not tested on real devices yet.", {"text": "New launch date", "at": "0:05"}, ""],
            "decisions": [{"text": "Launch on the 20th", "at": "soon"}],
            "action_items": [{"who": "Sita", "what": "Test payments", "when": "Friday"}, "Book a room"]}
    n = s.normalize(data, turns)
    assert n["key_points"] == [{"text": "Payments are not tested on real devices yet.", "at": "1:10", "at_found": True},
                               {"text": "New launch date", "at": "0:05"}]
    assert n["decisions"][0]["at_found"]  # "soon" is not a time
    assert n["action_items"][0] == {"who": "Sita", "what": "Test payments", "when": "Friday", "at": "2:10", "at_found": True}
    assert n["action_items"][1]["what"] == "Book a room" and n["action_items"][1]["who"] == ""


def test_a_time_with_nothing_like_the_note_nearby_is_replaced():
    turns = [{"speaker": "A", "start": 5, "text": "Hello everyone."},
             {"speaker": "B", "start": 300, "text": "Ram updates the documentation by Monday."}]
    n = s.normalize({"summary": "x", "key_points": [], "decisions": [],
                     "action_items": [{"who": "Ram", "what": "Update the documentation", "when": "Monday", "at": "0:00"}]}, turns)
    assert n["action_items"][0]["at"] == "5:00" and n["action_items"][0]["at_found"]
    kept = s.normalize({"summary": "x", "key_points": [{"text": "Ram updates the documentation", "at": "5:10"}],
                        "decisions": [], "action_items": []}, turns)
    assert kept["key_points"][0] == {"text": "Ram updates the documentation", "at": "5:10"}


def test_prompts_cover_nepali_english_asr_errors_and_strict_grounding():
    for prompt in (s.SYSTEM, s.CLOUD_SYSTEM):
        low = prompt.lower()
        assert "nepali" in low and "english" in low
        assert "speech error" in low or "asr" in low
        assert "never invent" in low
        assert "open_questions" in prompt
        assert "decisions" in prompt
        assert "action_items" in prompt


def test_normalize_keeps_open_questions_when_returned():
    turns = [{"speaker": "A", "start": 10, "text": "Should we upgrade Graph API before launch?"}]
    n = s.normalize(
        {
            "summary": "Discussed Graph API.",
            "decisions": [],
            "action_items": [],
            "open_questions": [{"text": "Should we upgrade Graph API before launch?", "at": "0:10"}],
            "key_points": [],
        },
        turns,
    )
    assert n["open_questions"] == [{"text": "Should we upgrade Graph API before launch?", "at": "0:10"}]


def test_custom_glossary_is_parsed_and_fed_to_notes_prompt():
    terms = s.glossary_terms("Wispr Flow, Graph API\nWispr Flow\nSahas, Sita")
    assert terms == ["Wispr Flow", "Graph API", "Sahas", "Sita"]

    prompt = s.with_glossary(s.SYSTEM, "Wispr Flow\nGraph API")
    assert "Wispr Flow" in prompt and "Graph API" in prompt
    assert s.with_glossary(s.SYSTEM, "") == s.SYSTEM


def test_pipeline_passes_settings_glossary_to_notes_model(tmp_path, monkeypatch):
    from just_notes import pipeline
    from just_notes.settings import Settings

    seen_systems = []

    class FakeLocal:
        def __init__(self, path):
            self.path = path

        def notes(self, system, user, max_tokens=1500):
            seen_systems.append(system)
            return {
                "summary": "Discussed Wispr Flow and Graph API.",
                "key_points": [],
                "decisions": [],
                "action_items": [],
                "open_questions": [],
            }, s.CallStats(calls=1), "{}"

    monkeypatch.setattr(pipeline, "NotesModel", FakeLocal)
    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"x")

    writer = pipeline.NotesWriter()
    settings = Settings(names_and_words="Wispr Flow, Graph API, Sahas")
    transcript = [{"speaker": "S1", "start": 0.0, "end": 3.0, "text": "We use Graph API.", "lang": "en"}]
    writer.write(model_path, transcript, settings=settings)

    assert seen_systems
    assert all("Wispr Flow" in sys_p and "Graph API" in sys_p and "Sahas" in sys_p for sys_p in seen_systems)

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

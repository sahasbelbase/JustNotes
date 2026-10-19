"""Counting checks on meeting notes."""

from lab.notes_bench import score


def test_numbers_are_found_as_digits_or_words():
    assert score.numbers("twelve point five euros, a hundred and fifty, 25% and the 20th") == {12.5, 150.0, 25.0, 20.0}
    assert score.numbers("twenty five") == {25.0}
    assert score.numbers("First we looked at it for a second") == set()


def test_checks_count_style_problems_and_numbers_never_said():
    meeting = {"duration_sec": 600, "turns": [{"speaker": "A", "start": 5, "text": "It costs twelve euros, not fifteen."}]}
    record = {"notes": {"summary": "Price talk. Overall it went well; the price is 12 euros — maybe 30.",
                        "key_points": [{"text": "Price is 12 euros", "at": "0:05"}], "decisions": [],
                        "action_items": [{"who": "A", "what": "Check price", "when": "", "at": "11:00"}]}}
    c = score.checks(record, meeting)
    assert c["usable"] and c["summary_sentences"] == 2
    assert (c["dashes"], c["semicolons"], c["filler"]) == (1, 1, ["Overall"])
    assert c["invented_numbers"] == [30.0] and c["times_past_end"] == 1
    assert score.checks({"error": "never finished"}, meeting) == {"usable": False, "error": "never finished"}

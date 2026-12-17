"""The note library: saving, search in Nepali, English and mixed text, and action items."""

import pytest

from just_notes.store import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "notes.sqlite")
    yield s
    s.close()


NOTES = {"summary": "Launch moves to the 20th if payments pass.",
         "key_points": [{"text": "The backend is done.", "at": "0:06"}],
         "decisions": [{"text": "Launch on the 20th if payments pass.", "at": "0:21"}],
         "action_items": [{"who": "Sita", "what": "Test payments on real devices", "when": "Friday", "at": "0:21"},
                          {"who": "", "what": "Book a room", "when": "", "at": "0:30"}]}


def test_a_note_round_trips_with_its_transcript_and_notes(store):
    turns = [{"speaker": "S1", "start": 0.0, "end": 3.0, "text": "Payments अझै real device मा test भएको छैन।", "lang": "mixed"}]
    note_id = store.add("Weekly sync", transcript=turns, notes=NOTES, languages=["en", "ne"], duration=34.5)
    note = store.get(note_id)
    assert note["transcript"] == turns and note["notes"] == NOTES and note["languages"] == ["en", "ne"]
    assert note["status"] == "ready" and note["done_tasks"] == []
    with pytest.raises(ValueError):
        store.update(note_id, colour="red")


def test_search_finds_nepali_english_and_mixed_words(store):
    a = store.add("बजेट बैठक", transcript=[{"speaker": "S1", "start": 0, "text": "अर्को सोमबार नयाँ बजेट आउँछ।"}])
    b = store.add("Weekly sync", transcript=[{"speaker": "S1", "start": 0, "text": "Payments अझै real device मा test भएको छैन।"}],
                  notes=NOTES)
    assert [r["id"] for r in store.search("बजेट")] == [a]
    assert [r["id"] for r in store.search("सोमबार")] == [a]  # inside the transcript
    assert [r["id"] for r in store.search("payments")] == [b]  # any case
    assert [r["id"] for r in store.search("device भएको")] == [b]  # both words, either script
    assert store.search("payments सोमबार") == []
    c = store.add("Tools", transcript=[{"speaker": "S1", "start": 0, "text": "She said we should try an AI tool. यो ठीक छ।"}])
    assert [r["id"] for r in store.search("AI")] == [c]  # too short for the index: a whole word, not "said"
    assert [r["id"] for r in store.search("छ")] == [c]  # not inside "आउँछ" or "छैन"
    assert "[" in store.search("Sita")[0]["snippet"]  # the match is marked in the snippet


def test_search_follows_edits_and_deletes(store):
    note_id = store.add("Draft", transcript=[{"speaker": "S1", "start": 0, "text": "old words"}])
    store.update(note_id, transcript=[{"speaker": "S1", "start": 0, "text": "fresh words"}])
    assert store.search("old") == [] and store.search("fresh")[0]["id"] == note_id
    store.delete(note_id)
    assert store.search("fresh") == [] and store.get(note_id) is None


def test_open_action_items_come_from_every_note_until_ticked(store):
    first = store.add("Older", created=100, notes=NOTES)
    store.add("Newer", created=200, notes={**NOTES, "action_items": [{"who": "Ram", "what": "Update docs", "when": "", "at": "1:00"}]})
    assert [t["what"] for t in store.open_tasks()] == ["Test payments on real devices", "Book a room", "Update docs"]
    store.set_task_done(first, 0, True)
    assert [t["what"] for t in store.open_tasks()] == ["Book a room", "Update docs"]
    assert store.get(first)["done_tasks"] == [0]
    store.update(first, notes=NOTES)  # notes written again: ticks start over
    assert len(store.open_tasks()) == 3


def test_marked_moments_are_kept_and_old_libraries_gain_the_column(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)  # a library made before marks existed
    db.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, title TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'meeting', "
               "created REAL NOT NULL, duration REAL NOT NULL DEFAULT 0, languages TEXT NOT NULL DEFAULT '[]', "
               "speakers TEXT NOT NULL DEFAULT '{}', audio TEXT, transcript TEXT NOT NULL DEFAULT '[]', notes TEXT, "
               "notes_model TEXT, status TEXT NOT NULL DEFAULT 'ready')")
    db.commit()
    db.close()
    s = Store(path)
    note_id = s.add("Old", marks=[12.5])
    assert s.get(note_id)["marks"] == [12.5]
    s.close()


def test_search_handles_special_characters_gracefully(store):
    store.add("Project Status", transcript=[{"speaker": "S1", "start": 0, "text": "Feature *&^%$#@! and 'quotes' and \"double\""}])
    assert isinstance(store.search('"""'), list)
    assert isinstance(store.search("'''"), list)
    assert isinstance(store.search("AND OR NOT ()*^%"), list)
    assert isinstance(store.search(""), list)
    assert isinstance(store.search("   "), list)


def test_rename_speakers_updates_notes_and_preserves_done_tasks(tmp_path):
    from just_notes.store import Store

    store = Store(tmp_path / "n.sqlite")
    nid = store.add(
        "Standup",
        speakers={"S1": "", "S2": ""},
        transcript=[{"speaker": "S1", "start": 0.0, "end": 2.0, "text": "Hi", "lang": "en"}],
        notes={
            "summary": "S1 and S2 agreed on launch.",
            "decisions": [{"text": "Speaker 2 leads release.", "at": "0:01"}],
            "action_items": [{"who": "S2", "what": "Deploy Graph API", "when": "Friday", "at": "0:02"}],
            "open_questions": [],
            "key_points": [],
        },
    )
    store.set_task_done(nid, 0, True)

    store.rename_speakers(nid, {"S1": "Sahas", "S2": "Sita"})
    note = store.get(nid)
    assert note["done_tasks"] == [0]
    assert note["speakers"] == {"S1": "Sahas", "S2": "Sita"}
    assert note["notes"]["summary"] == "Sahas and Sita agreed on launch."
    assert note["notes"]["decisions"][0]["text"] == "Sita leads release."
    assert note["notes"]["action_items"][0]["who"] == "Sita"

    # Re-renaming updates previously stored name cleanly without losing done_tasks
    store.rename_speakers(nid, {"S1": "Sahas", "S2": "Ram"})
    note2 = store.get(nid)
    assert note2["done_tasks"] == [0]
    assert note2["notes"]["action_items"][0]["who"] == "Ram"
    assert note2["notes"]["summary"] == "Sahas and Ram agreed on launch."


def test_store_counts_and_bulk_queries_avoid_n_plus_one(store, monkeypatch):
    n1 = store.add("Meeting 1", kind="meeting", created=100, speakers={"S1": "Alice"}, notes=NOTES)
    n2 = store.add("Memo 1", kind="memo", created=200, speakers={"S1": "Bob"},
                   notes={"summary": "Solo", "key_points": [], "decisions": [],
                          "action_items": [{"who": "S1", "what": "Send notes", "when": "", "at": "0:05"}]})
    store.add("Empty", kind="memo", created=300)
    store.set_task_done(n1, 0, True)

    assert store.counts() == (3, 2)

    # list() and open_tasks() must not fall back to per-note store.get()
    monkeypatch.setattr(store, "get", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("N+1 store.get() called")))

    all_notes = store.list()
    assert len(all_notes) == 3
    assert len(store.list(kind="memo")) == 2
    assert next(n for n in all_notes if n["id"] == n1)["done_tasks"] == [0]

    tasks = store.open_tasks()
    assert [t["what"] for t in tasks] == ["Book a room", "Send notes"]
    assert tasks[0]["speakers"] == {"S1": "Alice"}
    assert tasks[1]["speakers"] == {"S1": "Bob"}
    assert store.counts() == (3, 2)

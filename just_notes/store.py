"""The note library: one SQLite file in the app's data folder, with search in Nepali and English.

Search uses SQLite's trigram index: it matches any run of three or more characters, so it doesn't
depend on how words are split (Kriti joins and splits Nepali words its own way) and works the same
for Devanagari and Latin text. Shorter words ("छ", "AI") are found by a scan, as whole words only.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional

from .notes.summarize import apply_names_to_notes, speaker_display_name
from .paths import app_data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'meeting',          -- meeting | memo
    created REAL NOT NULL,                         -- unix time
    duration REAL NOT NULL DEFAULT 0,              -- seconds of audio
    languages TEXT NOT NULL DEFAULT '[]',          -- ["ne", "en"]
    speakers TEXT NOT NULL DEFAULT '{}',           -- {"S1": "You", "S2": "Ram"}
    audio TEXT,                                    -- the recording, if kept
    transcript TEXT NOT NULL DEFAULT '[]',         -- [{"speaker", "start", "end", "text", "lang"}]
    notes TEXT,                                    -- the notes (summarize.NOTES_SCHEMA), once written
    notes_model TEXT,                              -- which model wrote them
    status TEXT NOT NULL DEFAULT 'ready',          -- recording | transcribing | writing | ready | failed
    marks TEXT NOT NULL DEFAULT '[]'               -- seconds the user marked as important
);
CREATE TABLE IF NOT EXISTS done_tasks (
    note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,                          -- position in the note's action_items
    PRIMARY KEY (note_id, idx)
);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(title, body, tokenize='trigram');
"""

JSON_FIELDS = ("languages", "speakers", "transcript", "notes", "marks")


def default_path() -> Path:
    return app_data_dir() / "notes.sqlite"


def note_text(row: dict) -> str:
    """Everything searchable in a note: the transcript and the notes."""
    parts = [t.get("text", "") for t in row.get("transcript") or []]
    notes = row.get("notes") or {}
    parts.append(notes.get("summary", ""))
    for key in ("key_points", "decisions"):
        parts += [n.get("text", "") for n in notes.get(key, [])]
    for a in notes.get("action_items", []):
        parts += [a.get("who", ""), a.get("what", ""), a.get("when", "")]
    return "\n".join(p for p in parts if p)


class Store:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or default_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(SCHEMA)
            columns = {r[1] for r in self._db.execute("PRAGMA table_info(notes)")}
            if "marks" not in columns:  # a library from before marks were kept
                self._db.execute("ALTER TABLE notes ADD COLUMN marks TEXT NOT NULL DEFAULT '[]'")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ── Notes ──────────────────────────────────────────────────────────────

    def add(self, title: str, kind: str = "meeting", created: Optional[float] = None, **fields) -> int:
        with self._lock, self._db:
            cur = self._db.execute("INSERT INTO notes (title, kind, created) VALUES (?, ?, ?)",
                                   (title, kind, created if created is not None else time.time()))
            note_id = cur.lastrowid
        if fields:
            self.update(note_id, **fields)
        else:
            self._reindex(note_id)
        return note_id

    def update(self, note_id: int, **fields) -> None:
        if not fields:
            return
        unknown = set(fields) - {"title", "kind", "created", "duration", "languages", "speakers", "audio", "transcript",
                                 "notes", "notes_model", "status", "marks"}
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        values = [json.dumps(v, ensure_ascii=False) if k in JSON_FIELDS else v for k, v in fields.items()]
        with self._lock, self._db:
            self._db.execute(f"UPDATE notes SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", (*values, note_id))
            if "notes" in fields:  # new notes, new action items: earlier ticks no longer line up
                self._db.execute("DELETE FROM done_tasks WHERE note_id = ?", (note_id,))
        if {"title", "transcript", "notes"} & set(fields):
            self._reindex(note_id)

    def rename_speakers(self, note_id: int, new_speakers: dict) -> None:
        """Update speaker names and propagate them through saved notes without clearing done_tasks."""
        cleaned = {k: str(v or "").strip() for k, v in (new_speakers or {}).items()}
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT title, speakers, transcript, notes FROM notes WHERE id = ?",
                (note_id,),
            ).fetchone()
            if row is None:
                return
            old_speakers = json.loads(row["speakers"]) if row["speakers"] else {}
            old_notes = json.loads(row["notes"]) if row["notes"] else None
            transcript = json.loads(row["transcript"]) if row["transcript"] else []
            replacements = {}
            for key, new_val in cleaned.items():
                target = new_val or speaker_display_name(key, {})
                old_val = (old_speakers.get(key) or "").strip()
                if old_val and old_val != target:
                    replacements[old_val] = target
                if key != target:
                    replacements[key] = target
                m = re.fullmatch(r"S(\d+)", key or "")
                if m and f"Speaker {m[1]}" != target:
                    replacements[f"Speaker {m[1]}"] = target
            notes = apply_names_to_notes(old_notes, replacements) if old_notes else old_notes
            self._db.execute(
                "UPDATE notes SET speakers = ?, notes = ? WHERE id = ?",
                (
                    json.dumps(cleaned, ensure_ascii=False),
                    json.dumps(notes, ensure_ascii=False) if notes is not None else None,
                    note_id,
                ),
            )
            self._db.execute("DELETE FROM search WHERE rowid = ?", (note_id,))
            self._db.execute(
                "INSERT INTO search (rowid, title, body) VALUES (?, ?, ?)",
                (note_id, row["title"], note_text({"transcript": transcript, "notes": notes})),
            )

    @staticmethod
    def _row_to_note(row, done: set) -> dict:
        out = dict(row)
        for k in JSON_FIELDS:
            out[k] = json.loads(out[k]) if out[k] else None
        out["done_tasks"] = sorted(done)
        return out

    def get(self, note_id: int) -> Optional[dict]:
        with self._lock:
            row = self._db.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
            done = {r[0] for r in self._db.execute("SELECT idx FROM done_tasks WHERE note_id = ?", (note_id,))}
        if row is None:
            return None
        return self._row_to_note(row, done)

    def list(self, kind: Optional[str] = None, limit: int = 500) -> List[dict]:
        """Newest first."""
        sql = "SELECT * FROM notes" + (" WHERE kind = ?" if kind else "") + " ORDER BY created DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(sql, (kind, limit) if kind else (limit,)).fetchall()
            done_by_note: dict[int, set[int]] = {}
            for note_id, idx in self._db.execute("SELECT note_id, idx FROM done_tasks"):
                done_by_note.setdefault(note_id, set()).add(idx)
        return [self._row_to_note(r, done_by_note.get(r["id"], set())) for r in rows]

    def delete(self, note_id: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            self._db.execute("DELETE FROM search WHERE rowid = ?", (note_id,))

    # ── Action items ───────────────────────────────────────────────────────

    def set_task_done(self, note_id: int, idx: int, done: bool) -> None:
        with self._lock, self._db:
            if done:
                self._db.execute("INSERT OR IGNORE INTO done_tasks (note_id, idx) VALUES (?, ?)", (note_id, idx))
            else:
                self._db.execute("DELETE FROM done_tasks WHERE note_id = ? AND idx = ?", (note_id, idx))

    def open_tasks(self) -> List[dict]:
        """Action items not ticked off yet, from every note, oldest note first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, created, speakers, notes FROM notes WHERE notes IS NOT NULL ORDER BY created ASC"
            ).fetchall()
            done_by_note: dict[int, set[int]] = {}
            for note_id, idx in self._db.execute("SELECT note_id, idx FROM done_tasks"):
                done_by_note.setdefault(note_id, set()).add(idx)
        out = []
        for r in rows:
            notes = json.loads(r["notes"]) if r["notes"] else None
            if not notes:
                continue
            action_items = notes.get("action_items") or []
            if not action_items:
                continue
            speakers = json.loads(r["speakers"]) if r["speakers"] else None
            done = done_by_note.get(r["id"], set())
            for i, a in enumerate(action_items):
                if i not in done:
                    out.append({
                        **a,
                        "note_id": r["id"],
                        "idx": i,
                        "note_title": r["title"],
                        "created": r["created"],
                        "speakers": speakers,
                    })
        return out

    def counts(self) -> tuple[int, int]:
        """Return (total_notes, open_action_items) without deserializing transcripts."""
        with self._lock:
            note_count = self._db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
            rows = self._db.execute("SELECT id, notes FROM notes WHERE notes IS NOT NULL").fetchall()
            done_by_note: dict[int, set[int]] = {}
            for note_id, idx in self._db.execute("SELECT note_id, idx FROM done_tasks"):
                done_by_note.setdefault(note_id, set()).add(idx)
        open_count = 0
        for r in rows:
            notes = json.loads(r["notes"]) if r["notes"] else None
            items = (notes or {}).get("action_items") or []
            if not items:
                continue
            done = done_by_note.get(r["id"], set())
            open_count += sum(1 for i in range(len(items)) if i not in done)
        return int(note_count), open_count

    # ── Search ─────────────────────────────────────────────────────────────

    def _reindex(self, note_id: int) -> None:
        note = self.get(note_id)
        if note is None:
            return
        with self._lock, self._db:
            self._db.execute("DELETE FROM search WHERE rowid = ?", (note_id,))
            self._db.execute("INSERT INTO search (rowid, title, body) VALUES (?, ?, ?)", (note_id, note["title"], note_text(note)))

    def search(self, query: str, limit: int = 50) -> List[dict]:
        """[{"id", "title", "snippet"}], best match first. Every word of the query must appear."""
        words = [w for w in query.split() if w]
        if not words:
            return []
        with self._lock:
            rows = []
            if all(len(w) >= 3 for w in words):
                try:
                    match = " AND ".join('"' + w.replace('"', '""') + '"' for w in words)
                    rows = self._db.execute(
                        "SELECT rowid, title, snippet(search, 1, '[', ']', '…', 12) FROM search WHERE search MATCH ? "
                        "ORDER BY bm25(search) LIMIT ?", (match, limit)).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows and not all(len(w) >= 3 for w in words):
                # the trigram index can't look up one- or two-letter words: scan, and match whole words only
                try:
                    cond = " AND ".join("(title LIKE ? OR body LIKE ?)" for _ in words)
                    args = [x for w in words for x in (f"%{w}%", f"%{w}%")]
                    found = self._db.execute(f"SELECT rowid, title, body FROM search WHERE {cond}", args).fetchall()
                    for rowid, title, body in found:
                        text = f"{title}\n{body}"
                        hits = [_whole_word(w).search(text) for w in words]
                        if all(hits):
                            start = max(0, hits[0].start() - 60)
                            rows.append((rowid, title, text[start:hits[0].end() + 60]))
                    rows = rows[:limit]
                except sqlite3.OperationalError:
                    rows = []
        return [{"id": r[0], "title": r[1], "snippet": r[2]} for r in rows]


def _whole_word(word: str) -> "re.Pattern":
    """A word not inside a longer one, in either script ("AI" not in "said", "छ" not in "छैन")."""
    letters = r"\w\u0900-\u0963\u0966-\u097F"  # the Devanagari block, except the । and ॥ marks
    return re.compile(rf"(?<![{letters}]){re.escape(word)}(?![{letters}])", re.IGNORECASE)

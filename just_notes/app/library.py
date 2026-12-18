"""All notes: newest first, grouped by day, with search and the open action items beside them."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QVBoxLayout, QWidget)

from . import icons
from .widgets import (deadline, Card, Clickable, Segmented, button, clear, clock, day_group, eyebrow, label, lang_chip, when,
                      with_names)

STATUS_TEXT = {"recording": "Recording", "transcribing": "Writing the transcript", "writing": "Writing notes",
               "failed": "Notes couldn't be written", "needs_model": "Transcript ready · notes need setting up"}


class LibraryPage(QWidget):
    open_note = Signal(int)
    privacy = Signal()

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.filter = "all"
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        page = QVBoxLayout(body)
        page.setContentsMargins(36, 28, 36, 36)
        page.setSpacing(16)

        top = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(2)
        heading.addWidget(label("All notes", size=20, bold=True))
        self.count = label("", "helpText")
        heading.addWidget(self.count)
        top.addLayout(heading)
        top.addStretch()
        search = QFrame()
        search.setObjectName("searchField")
        sbox = QHBoxLayout(search)
        sbox.setContentsMargins(10, 4, 10, 4)
        sbox.setSpacing(6)
        glass = QLabel()
        glass.setPixmap(icons.pixmap("search", size=15))
        sbox.addWidget(glass)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Search notes and transcripts, in Nepali or English")
        self.query.setStyleSheet("background: transparent; border: none; padding: 4px 0;")
        self.query.setClearButtonEnabled(True)
        self.query.setMinimumWidth(320)
        sbox.addWidget(self.query)
        top.addWidget(search)
        page.addLayout(top)
        self._debounce = QTimer(self, singleShot=True, interval=200)
        self._debounce.timeout.connect(self.refresh)
        self.query.textChanged.connect(lambda _: self._debounce.start())

        self.chips = Segmented([("all", "All"), ("meeting", "Meetings"), ("memo", "Voice memos"), ("tasks", "With open tasks")], "all")
        self.chips.changed.connect(self._set_filter)
        page.addWidget(self.chips)

        columns = QHBoxLayout()
        columns.setSpacing(24)
        self.list = QVBoxLayout()
        self.list.setSpacing(8)
        left = QWidget()
        left.setLayout(self.list)
        columns.addWidget(left, 3)
        side = QVBoxLayout()
        side.setSpacing(12)
        self.tasks_card = Card()
        side.addWidget(self.tasks_card)
        private = Card()
        row = QHBoxLayout()
        lock = QLabel()
        lock.setPixmap(icons.pixmap("lock", color="#10B981", size=18))
        row.addWidget(lock, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.addWidget(label("Private by default", bold=True))
        text.addWidget(label("Audio, transcripts and notes stay on this computer. Nothing is sent anywhere.", "helpText", wrap=True))
        link = button("Privacy settings", "linkBtn", on_click=self.privacy.emit)
        text.addWidget(link, 0, Qt.AlignmentFlag.AlignLeft)
        row.addLayout(text, 1)
        private.box.addLayout(row)
        side.addWidget(private)
        side.addStretch()
        right = QWidget()
        right.setLayout(side)
        right.setMinimumWidth(280)
        right.setMaximumWidth(360)
        columns.addWidget(right, 2, Qt.AlignmentFlag.AlignTop)
        page.addLayout(columns)
        page.addStretch()

    def _set_filter(self, key: str) -> None:
        self.filter = key
        self.refresh()

    def refresh(self) -> None:
        notes = self.store.list()
        tasks = self.store.open_tasks()
        open_by_note = {}
        for t in tasks:
            open_by_note[t["note_id"]] = open_by_note.get(t["note_id"], 0) + 1
        self.count.setText(f"{len(notes)} note{'s' if len(notes) != 1 else ''} · {len(tasks)} open action item{'s' if len(tasks) != 1 else ''}")
        q = self.query.text().strip()
        snippets = {}
        if q:
            hits = self.store.search(q)
            snippets = {h["id"]: h["snippet"] for h in hits}
            order = {h["id"]: i for i, h in enumerate(hits)}
            notes = sorted((n for n in notes if n["id"] in order), key=lambda n: order[n["id"]])
        if self.filter in ("meeting", "memo"):
            notes = [n for n in notes if n["kind"] == self.filter]
        elif self.filter == "tasks":
            notes = [n for n in notes if open_by_note.get(n["id"])]

        clear(self.list)
        if not notes:
            empty = Card()
            empty.box.addWidget(label("Nothing found." if q or self.filter != "all" else
                                      "No notes yet. Press New recording to record a meeting or a voice memo.", "lead", wrap=True))
            self.list.addWidget(empty)
        group = None
        for n in notes:
            g = "Search results" if q else day_group(n["created"])
            if g != group:
                group = g
                self.list.addWidget(eyebrow(g))
            self.list.addWidget(self._card(n, open_by_note.get(n["id"], 0), snippets.get(n["id"])))
        self.list.addStretch()
        self._tasks(tasks)

    def _card(self, n: dict, open_tasks: int, snippet) -> QWidget:
        card = Clickable()
        card.clicked.connect(lambda nid=n["id"]: self.open_note.emit(nid))
        box = QVBoxLayout(card)
        box.setContentsMargins(0, 0, 0, 0)  # the card style pads it
        box.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(label(n["title"], size=15, bold=True))
        top.addStretch()
        people = len(n["speakers"] or {})
        meta = f"{when(n['created'])} · {clock(n['duration'])}" + (f" · {people} {'people' if people != 1 else 'person'}" if people else "")
        top.addWidget(label(meta, "helpText"))
        box.addLayout(top)
        notes = n["notes"] or {}
        if snippet:
            text = snippet.replace("\n", " ")
        elif n["status"] != "ready":
            text = STATUS_TEXT.get(n["status"], n["status"])
        else:
            text = with_names(notes.get("summary", ""), n["speakers"] or {})
        body = label(text, wrap=True, color="#3C4043")
        box.addWidget(body)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        for lang in n["languages"] or []:
            chips.addWidget(lang_chip(lang))
        counts = []
        if open_tasks:
            counts.append(f"{open_tasks} open action item{'s' if open_tasks != 1 else ''}")
        if notes.get("decisions"):
            counts.append(f"{len(notes['decisions'])} decision{'s' if len(notes['decisions']) != 1 else ''}")
        if counts:
            chips.addWidget(label(" · ".join(counts), "helpText"))
        chips.addStretch()
        box.addLayout(chips)
        return card

    def _tasks(self, tasks: list) -> None:
        clear(self.tasks_card.box)
        self.tasks_card.box.addWidget(label("Open action items", size=14, bold=True))
        self.tasks_card.box.addWidget(label("From every meeting and memo, oldest first", "helpText"))
        if not tasks:
            self.tasks_card.box.addWidget(label("Nothing open.", "helpText"))
        for t in tasks[:12]:
            row = QHBoxLayout()
            tick = QCheckBox()
            tick.toggled.connect(lambda done, t=t: (self.store.set_task_done(t["note_id"], t["idx"], done), QTimer.singleShot(300, self.refresh)))
            row.addWidget(tick, 0, Qt.AlignmentFlag.AlignTop)
            names = t.get("speakers") if t.get("speakers") is not None else ((self.store.get(t["note_id"]) or {}).get("speakers") or {})
            who = with_names(t.get("who") or "", names) or "Not assigned"
            text = QVBoxLayout()
            text.setSpacing(0)
            text.addWidget(label(f"<b>{who}</b> {with_names(t['what'], names)}", wrap=True))
            text.addWidget(label(" · ".join(x for x in (deadline(t.get("when")), t["note_title"]) if x), "helpText", wrap=True))
            row.addLayout(text, 1)
            self.tasks_card.box.addLayout(row)

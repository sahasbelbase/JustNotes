"""The main window: Just Talk's sidebar on the left, one screen at a time on the right."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

from .. import pipeline
from ..paths import model_home
from . import icons
from .library import LibraryPage
from .note_view import NotePage
from .recording import RecordingPage
from .settings_view import VERSION, SettingsPage
from .theme import ThemeManager
from .widgets import Card, button, clear, dot, label, logo_pixmap, with_names


class Engines:
    """Kriti, the English engine and the speaker voices, loaded once in the background."""

    def __init__(self, on_ready):
        self.kriti = self.english = self.recognizer = None
        self.english_name = ""
        self.ready = False
        self._on_ready = on_ready
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            from ..stt.kriti_engine import KritiEngine

            kriti = KritiEngine(model_home("kriti-onnx-v1"))
            if kriti.load():
                self.kriti = kriti
        except Exception as e:
            print(f"[Engines] Kriti: {e}", file=sys.stderr)
        try:
            from ..live import english_engine

            self.english, self.english_name = english_engine()
        except Exception as e:
            print(f"[Engines] English: {e}", file=sys.stderr)
        try:
            from ..audio.speaker_recognizer import SpeakerRecognizer

            recognizer = SpeakerRecognizer()
            if recognizer.is_available():
                self.recognizer = recognizer
        except Exception as e:
            print(f"[Engines] Speakers: {e}", file=sys.stderr)
        self.ready = True
        self._on_ready()

    def get(self) -> tuple:
        return self.kriti, self.english, self.recognizer

    def names(self) -> tuple:
        return ("Kriti" if self.kriti else ""), self.english_name

    def problem(self, language: str):
        if not self.ready:
            return "The speech engines are still getting ready. Try again in a few seconds."
        if language in ("mixed", "ne") and self.kriti is None:
            return "Kriti, the Nepali speech engine, isn't on this Mac."
        if language == "en" and self.english is None:
            return "No English speech engine is available."
        return None

    def describe(self, language: str) -> str:
        if not self.ready:
            return "Getting the speech engines ready…"
        parts = []
        if language in ("mixed", "ne"):
            parts.append("Nepali: Kriti")
        if language in ("mixed", "en") and self.english_name:
            parts.append(f"English: {self.english_name}")
        return " · ".join(parts)


class _Bridge(QObject):
    engines_ready = Signal()
    note_changed = Signal(int)
    status = Signal(str)


class TasksPage(QWidget):
    open_note = Signal(int)

    def __init__(self, store):
        super().__init__()
        self.store = store
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        self.box = QVBoxLayout(body)
        self.box.setContentsMargins(36, 28, 36, 36)
        self.box.setSpacing(12)

    def refresh(self) -> None:
        clear(self.box)
        tasks = self.store.open_tasks()
        self.box.addWidget(label("Action items", size=20, bold=True))
        self.box.addWidget(label(f"{len(tasks)} open, from every meeting and memo, oldest first", "helpText"))
        by_note = {}
        for t in tasks:
            by_note.setdefault((t["note_id"], t["note_title"]), []).append(t)
        if not tasks:
            empty = Card()
            empty.box.addWidget(label("Nothing open. Action items from your notes show up here.", "lead", wrap=True))
            self.box.addWidget(empty)
        for (note_id, title), items in by_note.items():
            card = Card()
            head = QHBoxLayout()
            head.addWidget(label(title, size=14, bold=True))
            head.addStretch()
            head.addWidget(button("Open note", "linkBtn", on_click=lambda _=False, n=note_id: self.open_note.emit(n)))
            card.box.addLayout(head)
            names = (self.store.get(note_id) or {}).get("speakers") or {}
            for t in items:
                row = QHBoxLayout()
                tick = QCheckBox()
                tick.toggled.connect(lambda on, t=t: (self.store.set_task_done(t["note_id"], t["idx"], on), QTimer.singleShot(300, self.refresh)))
                row.addWidget(tick, 0, Qt.AlignmentFlag.AlignTop)
                who = with_names(t.get("who") or "", names) or "Not assigned"
                text = QVBoxLayout()
                text.setSpacing(0)
                text.addWidget(label(f"<b>{who}</b> {with_names(t['what'], names)}", wrap=True))
                text.addWidget(label(f"By {t['when']}" if t.get("when") else "No date given", "helpText"))
                row.addLayout(text, 1)
                card.box.addLayout(row)
            self.box.addWidget(card)
        self.box.addStretch()


class VoicePage(QWidget):
    """My voice: what exists so far, honestly. Training comes after the voice comparison."""

    def __init__(self):
        super().__init__()
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(36, 28, 36, 36)
        self.box.setSpacing(14)

    def refresh(self) -> None:
        clear(self.box)
        self.box.addWidget(label("My voice", size=20, bold=True))
        self.box.addWidget(label("A voice that sounds like you, in Nepali and English. Made and kept on this Mac.", "helpText"))
        status = Card()
        status.box.addWidget(label("Not trained yet", size=15, bold=True))
        status.box.addWidget(label("Three voice models were tried on your recordings. Rate how they sound on the listening page; "
                                   "the best one is then trained on your voice, on this Mac.", wrap=True))
        status.box.addWidget(button("Open the listening test", "primaryBtn",
                                    on_click=lambda: QDesktopServices.openUrl(QUrl("http://127.0.0.1:8767/listen"))), 0, Qt.AlignmentFlag.AlignLeft)
        self.box.addWidget(status)
        meta = Path.home() / "Documents" / "JustNotes-lab" / "voice" / "step1" / "dataset" / "metadata.jsonl"
        if meta.exists():
            rows = [json.loads(x) for x in meta.read_text(encoding="utf-8").splitlines() if x.strip()]
            minutes = {}
            for r in rows:
                minutes[r["lang"]] = minutes.get(r["lang"], 0) + r["secs"] / 60
            card = Card()
            card.box.addWidget(label("Your recordings", size=14, bold=True))
            card.box.addWidget(label(f"{len(rows)} clips · {sum(minutes.values()):.0f} min · 48 kHz", "helpText"))
            for key, name in (("ne", "Nepali"), ("en", "English"), ("mixed", "Mixed")):
                card.box.addWidget(label(f"{name}: {minutes.get(key, 0):.1f} min"))
            self.box.addWidget(card)
        self.box.addStretch()


class MainWindow(QMainWindow):
    def __init__(self, store, settings):
        super().__init__()
        self.store, self.settings = store, settings
        self.writer = pipeline.NotesWriter()
        self.bridge = _Bridge()
        self.bridge.engines_ready.connect(self._engines_ready)
        self.bridge.note_changed.connect(self._note_changed)
        self.bridge.status.connect(self._set_status)
        self.engines = Engines(self.bridge.engines_ready.emit)
        self.setWindowTitle("Just Notes")
        self.resize(1240, 820)
        self.setMinimumSize(980, 640)

        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._sidebar())
        line = QFrame()
        line.setObjectName("hairline")
        line.setFixedWidth(1)
        root.addWidget(line)

        self.stack = QStackedWidget()
        self.library = LibraryPage(store)
        self.library.open_note.connect(self.open_note)
        self.library.privacy.connect(lambda: (self._go("settings"), self.settings_page.show_section("Privacy")))
        self.tasks = TasksPage(store)
        self.tasks.open_note.connect(self.open_note)
        self.recording = RecordingPage(store, settings, self.engines)
        self.recording.stopped.connect(self._stopped)
        self.recording.started.connect(lambda _: self._set_status("Recording", "#EF4444"))
        self.note = NotePage(store)
        self.note.back.connect(lambda: self._go("library"))
        self.note.rewrite.connect(self._rewrite)
        self.note.changed.connect(self._counts)
        self.voice = VoicePage()
        self.settings_page = SettingsPage(settings, self.engines)
        self.settings_page.appearance_changed.connect(self._appearance)
        self.pages = {"library": self.library, "tasks": self.tasks, "recording": self.recording, "note": self.note,
                      "voice": self.voice, "settings": self.settings_page}
        for page in self.pages.values():
            self.stack.addWidget(page)
        root.addWidget(self.stack, 1)
        self._go("library")
        self._idle = QTimer(self, interval=60000)
        self._idle.timeout.connect(self.writer.unload_if_idle)
        self._idle.start()

    # ── Sidebar ────────────────────────────────────────────────────────────

    def _sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(188)
        box = QVBoxLayout(side)
        box.setContentsMargins(12, 20, 12, 14)
        box.setSpacing(4)
        brand = QHBoxLayout()
        brand.setSpacing(8)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(26))
        brand.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label("Just Notes", size=13, bold=True))
        names.addWidget(label(f"v{VERSION}", "mutedLabel", size=10))
        brand.addLayout(names)
        brand.addStretch()
        box.addLayout(brand)
        box.addSpacing(16)
        record = button("New recording", "primaryBtn", icon="mic", icon_color="#FFFFFF", on_click=self.new_recording)
        record.setMinimumHeight(34)
        box.addWidget(record)
        box.addSpacing(10)
        self.nav = QButtonGroup(self)
        self.nav.setExclusive(True)
        self.nav_buttons = {}
        for key, text, icon_name in (("library", "All notes", "notes"), ("tasks", "Action items", "tasks"),
                                     ("voice", "My voice", "soundwave"), ("settings", "Settings", "settings")):
            b = QPushButton(text)
            b.setObjectName("navBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setIcon(icons.icon(icon_name, active_color=ThemeManager.get_tokens(False).accent))
            b.setIconSize(QSize(18, 18))
            b.clicked.connect(lambda _=False, k=key: self._go(k))
            self.nav.addButton(b)
            self.nav_buttons[key] = b
            box.addWidget(b)
        box.addStretch()
        status = QFrame()
        status.setObjectName("surfaceRaised")
        row = QHBoxLayout(status)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(6)
        self.status_dot = dot("#F59E0B", 7)
        row.addWidget(self.status_dot)
        self.status_text = label("Getting ready", size=11, bold=True)
        row.addWidget(self.status_text)
        row.addStretch()
        box.addWidget(status)
        return side

    def _set_status(self, text: str, color: str = "#10B981") -> None:
        if text in ("Writing notes",):
            color = "#3B82F6"
        elif text.startswith("Couldn't") or text.startswith("No notes"):
            color = "#F59E0B"
        self.status_text.setText(text)
        self.status_dot.setStyleSheet(f"background: {color}; border-radius: 3px;")
        if text in ("Notes ready", "Couldn't write notes"):
            QTimer.singleShot(4000, lambda: self._set_status("Ready") if not self.recording.is_recording() else None)

    def _engines_ready(self) -> None:
        self._set_status("Ready")
        self.recording.engine_note.setText(self.engines.describe(self.settings.language))

    def _counts(self) -> None:
        notes = len(self.store.list())
        tasks = len(self.store.open_tasks())
        self.nav_buttons["library"].setText(f"All notes  ·  {notes}" if notes else "All notes")
        self.nav_buttons["tasks"].setText(f"Action items  ·  {tasks}" if tasks else "Action items")

    # ── Navigation ─────────────────────────────────────────────────────────

    def _go(self, key: str) -> None:
        page = self.pages[key]
        if key == "library":
            self.library.refresh()
        elif key == "tasks":
            self.tasks.refresh()
        elif key == "voice":
            self.voice.refresh()
        self.stack.setCurrentWidget(page)
        if key in self.nav_buttons:
            self.nav_buttons[key].setChecked(True)
        else:
            checked = self.nav.checkedButton()
            if checked:
                self.nav.setExclusive(False)
                checked.setChecked(False)
                self.nav.setExclusive(True)
        self._counts()

    def new_recording(self) -> None:
        self.recording.prepare()
        self._go("recording")

    def open_note(self, note_id: int) -> None:
        self.note.show_note(note_id)
        self._go("note")
        self.nav_buttons["library"].setChecked(True)

    # ── After Stop ─────────────────────────────────────────────────────────

    def _stopped(self, note_id: int, audio, live) -> None:
        self.open_note(note_id)
        self._set_status("Writing the transcript", "#3B82F6")

        def work():
            try:
                lines = live.finish(audio)
                pipeline.finish_recording(self.store, note_id, audio, lines, self.settings, self.writer,
                                          progress=self.bridge.status.emit)
            except Exception as e:
                print(f"[Notes] {note_id}: {e}", file=sys.stderr)
                self.store.update(note_id, status="failed")
                self.bridge.status.emit("Couldn't write notes")
            self.bridge.note_changed.emit(note_id)

        threading.Thread(target=work, daemon=True).start()
        QTimer.singleShot(1500, lambda: self._note_changed(note_id))

    def _rewrite(self, note_id: int) -> None:
        def work():
            pipeline.rewrite_notes(self.store, note_id, self.settings, self.writer, progress=self.bridge.status.emit)
            self.bridge.note_changed.emit(note_id)

        self.store.update(note_id, status="writing")
        self._note_changed(note_id)
        threading.Thread(target=work, daemon=True).start()

    def _note_changed(self, note_id: int) -> None:
        if self.stack.currentWidget() is self.note and self.note.note_id == note_id:
            self.note.refresh()
        elif self.stack.currentWidget() is self.library:
            self.library.refresh()
        self._counts()

    def _appearance(self, value: str) -> None:
        from PySide6.QtWidgets import QApplication

        ThemeManager.apply_theme(QApplication.instance(), value)

    def closeEvent(self, event) -> None:
        if self.recording.is_recording():
            answer = QMessageBox.question(self, "Stop recording?", "A recording is still going. Stop it and keep it before closing?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.recording.stop()
        super().closeEvent(event)

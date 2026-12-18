"""Recording: choose the language, press Start, watch the transcript grow, Stop to get notes."""

from __future__ import annotations

import threading
import time
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QProgressBar, QScrollArea, QVBoxLayout, QWidget)

from ..audio.quality import assess_audio_quality
from ..live import LiveTranscriber, Speakers
from ..recorder import MicRecorder
from . import icons
from .widgets import SPEAKER_COLORS, Card, Segmented, button, clear, clock, dot, eyebrow, label, speaker_name

LANGUAGES = [("mixed", "Nepali and English"), ("ne", "नेपाली only"), ("en", "English only")]
SOURCES = [("room", "Room only"), ("room_and_call", "Room and online call")]
FEED_MS = 1500  # how often the recording so far goes to the speech engines


class _Bridge(QObject):
    lines = Signal(list)


class RecordingPage(QWidget):
    stopped = Signal(int, object, object, object)  # note id, audio, LiveTranscriber, AudioSource
    started = Signal(int)

    def __init__(self, store, settings, engines):
        super().__init__()
        self.store, self.settings, self.engines = store, settings, engines
        self.mic: Optional[MicRecorder] = None
        self.live: Optional[LiveTranscriber] = None
        self.note_id: Optional[int] = None
        self.marks: list = []
        self.session_profiles: dict = {}
        self._busy = False
        self._shown = 0
        self._last_quality_check = 0.0
        self._bridge = _Bridge()
        self._bridge.lines.connect(self._show_lines)
        self._tick = QTimer(self, interval=100)
        self._tick.timeout.connect(self._update_clock)
        self._feed_timer = QTimer(self, interval=FEED_MS)
        self._feed_timer.timeout.connect(self._feed)

        page = QVBoxLayout(self)
        page.setContentsMargins(36, 28, 36, 24)
        page.setSpacing(14)

        top = QHBoxLayout()
        self.pill = QLabel("Ready")
        self.pill.setStyleSheet("background: rgba(0,0,0,0.05); border-radius: 11px; padding: 3px 10px; font-weight: 700; font-size: 12px;")
        top.addWidget(self.pill)
        self.time = label("0:00", size=26, bold=True)
        self.time.setStyleSheet("font-family: 'JetBrains Mono'; font-size: 26px; font-weight: 700;")
        top.addWidget(self.time)
        top.addStretch()
        lock = QLabel()
        lock.setPixmap(icons.pixmap("lock", color="#10B981", size=15))
        top.addWidget(lock)
        top.addWidget(label("Heard and written down on this device", "helpText"))
        page.addLayout(top)

        page.addWidget(eyebrow("Title"))
        self.title = QLineEdit()
        self.title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent; border: 1px solid transparent; padding: 2px 0;")
        page.addWidget(self.title)

        choices = QHBoxLayout()
        choices.setSpacing(24)
        col = QVBoxLayout()
        col.addWidget(eyebrow("Listen to"))
        from ..audio.call_recorder import is_call_audio_available
        disabled_sources = [] if is_call_audio_available() else ["room_and_call"]
        self.source = Segmented(SOURCES, settings.listen_to, disabled=disabled_sources,
                                tips={"room_and_call": "Records room microphone and incoming call audio (Zoom/Meet/Teams)."})
        self.source.changed.connect(self._set_source)
        col.addWidget(self.source)
        choices.addLayout(col)
        col = QVBoxLayout()
        col.addWidget(eyebrow("Language"))
        self.language = Segmented(LANGUAGES, settings.language)
        self.language.changed.connect(self._set_language)
        col.addWidget(self.language)
        choices.addLayout(col)
        col = QVBoxLayout()
        col.addWidget(eyebrow("In-room speakers"))
        self.quick_enroll_btn = button("Quick enroll speakers", icon="people", on_click=self._open_quick_enroll)
        col.addWidget(self.quick_enroll_btn)
        choices.addLayout(col)
        choices.addStretch()
        page.addLayout(choices)

        self.quality_banner = Card("surfaceRaised")
        q_row = QHBoxLayout()
        q_row.setContentsMargins(0, 0, 0, 0)
        q_row.addWidget(dot("#F59E0B", 9))
        self.quality_label = label("", bold=True, color="#B45309", wrap=True)
        q_row.addWidget(self.quality_label, 1)
        self.quality_banner.box.addLayout(q_row)
        self.quality_banner.setVisible(False)
        page.addWidget(self.quality_banner)

        middle = QHBoxLayout()
        middle.setSpacing(20)
        transcript = Card()
        head = QHBoxLayout()
        head.addWidget(label("Live transcript", size=14, bold=True))
        head.addStretch()
        self.engine_note = label("", "helpText")
        head.addWidget(self.engine_note)
        transcript.box.addLayout(head)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        lines = QWidget()
        self.lines = QVBoxLayout(lines)
        self.lines.setSpacing(6)
        self.lines.addStretch()
        self.scroll.setWidget(lines)
        transcript.box.addWidget(self.scroll, 1)
        middle.addWidget(transcript, 3)
        self.speakers_card = Card()
        self.speakers_card.setMinimumWidth(240)
        self.speakers_card.setMaximumWidth(300)
        middle.addWidget(self.speakers_card, 1, Qt.AlignmentFlag.AlignTop)
        page.addLayout(middle, 1)

        bar = Card()
        row = QHBoxLayout()
        self.level = QProgressBar()
        self.level.setRange(0, 60)
        self.level.setTextVisible(False)
        self.level.setFixedWidth(140)
        row.addWidget(self.level)
        self.level_text = label("", "helpText")
        row.addWidget(self.level_text)
        row.addStretch()
        self.mark_btn = button("Mark this moment", icon="flag", on_click=self._mark)
        self.pause_btn = button("Pause", icon="pause", on_click=self._pause)
        self.start_btn = button("Start recording", "primaryBtn", icon="mic", icon_color="#FFFFFF", on_click=self.start)
        self.stop_btn = button("Stop and make notes", "primaryBtn", icon="stop", icon_color="#FFFFFF", on_click=self.stop)
        for b in (self.mark_btn, self.pause_btn, self.start_btn, self.stop_btn):
            row.addWidget(b)
        bar.box.addLayout(row)
        page.addWidget(bar)
        self._idle()

    # ── States ─────────────────────────────────────────────────────────────

    def prepare(self) -> None:
        """Shown when New recording is pressed: nothing records until Start."""
        if self.mic is not None:
            return
        now = time.localtime()
        self.title.setText(f"Meeting {now.tm_mday} {time.strftime('%b, %H:%M', now)}")
        self._idle()

    def _idle(self) -> None:
        recording = self.mic is not None
        self.mark_btn.setVisible(recording)
        self.pause_btn.setVisible(recording)
        self.stop_btn.setVisible(recording)
        self.start_btn.setVisible(not recording)
        self.language.setEnabled(not recording)
        self.source.setEnabled(not recording)
        self.level.setVisible(recording)
        self.level_text.setVisible(recording)
        self.engine_note.setText(self.engines.describe(self.settings.language))
        if not recording:
            self.pill.setText("Ready")
            self.pill.setStyleSheet("background: rgba(0,0,0,0.05); border-radius: 11px; padding: 3px 10px; font-weight: 700; font-size: 12px;")
            self.time.setText("0:00")
            self.quality_banner.setVisible(False)
            clear(self.lines)
            self.lines.addWidget(label("Press Start recording. The transcript appears here as people talk.", "helpText", wrap=True))
            self.lines.addStretch()
            self._speakers([])

    def _open_quick_enroll(self) -> None:
        from .voice_enroll_dialog import QuickEnrollDialog

        _, _, recognizer = self.engines.get()
        was_paused = bool(self.mic and not self.mic.paused)
        if self.mic is not None and was_paused:
            self.mic.paused = True
        dlg = QuickEnrollDialog(recognizer=recognizer, parent=self, existing=self.session_profiles)
        if dlg.exec():
            self.session_profiles = dict(dlg.session_profiles)
            if self.live is not None and self.live.speakers is not None:
                for name, emb in self.session_profiles.items():
                    self.live.speakers.add_enrolled(name, emb)
            self._speakers(sorted(self.session_profiles))
        if self.mic is not None and was_paused:
            self.mic.paused = False

    def _set_source(self, key: str) -> None:
        self.settings.listen_to = key
        self.settings.save()

    def _set_language(self, key: str) -> None:
        self.settings.language = key
        self.settings.save()
        self.engine_note.setText(self.engines.describe(key))

    def start(self) -> None:
        lang = self.language.current or self.settings.language
        source = self.source.current or self.settings.listen_to
        problem = self.engines.problem(lang)
        if problem:
            self.engine_note.setText(problem)
            return
        kriti, english, recognizer = self.engines.get()
        if english is not None and hasattr(english, "hotwords"):  # the custom glossary: names and terms heard right
            from ..notes.summarize import glossary_terms

            english.hotwords = ", ".join(glossary_terms(self.settings.names_and_words)) or None
        from ..audio.voice_profile import VoiceProfile, load_team_voiceprints

        profile = VoiceProfile.load()
        team_profiles = load_team_voiceprints()
        team_profiles.update(self.session_profiles)
        speakers = None
        if recognizer:
            speakers = Speakers(
                recognizer,
                enrolled_name=profile.name if profile else "",
                enrolled_emb=profile.embedding_array if profile else None,
                enrolled_profiles=team_profiles or None,
            )
        self.live = LiveTranscriber(
            kriti if lang != "en" else None,
            english if lang != "ne" else None,
            speakers,
            lang,
        )
        self.mic = MicRecorder(source=source)
        try:
            self.mic.start()
        except Exception as e:  # no microphone, or no permission
            self.mic = None
            self.engine_note.setText(f"Couldn't open the microphone: {e}")
            return
        self.marks = []
        self._shown = 0
        self._last_quality_check = 0.0
        self.note_id = self.store.add(self.title.text().strip() or "Meeting", status="recording")
        clear(self.lines)
        self.lines.addStretch()
        self.pill.setText("● Recording")
        self.pill.setStyleSheet("background: rgba(239,68,68,0.10); color: #B91C1C; border-radius: 11px; padding: 3px 10px; font-weight: 700; font-size: 12px;")
        self._idle()
        self._tick.start()
        self._feed_timer.start()
        self.started.emit(self.note_id)

    def stop(self) -> None:
        if self.mic is None:
            return
        self._tick.stop()
        self._feed_timer.stop()
        source = self.mic
        audio = source.stop()
        self.mic = None
        note_id, live = self.note_id, self.live
        self.store.update(note_id, title=self.title.text().strip() or "Meeting", marks=self.marks, status="transcribing",
                          duration=round(len(audio) / 16000, 1))
        self.live = None
        self._idle()
        self.stopped.emit(note_id, audio, live, source)

    def is_recording(self) -> bool:
        return self.mic is not None

    # ── While recording ────────────────────────────────────────────────────

    def _update_clock(self) -> None:
        if self.mic is None:
            return
        self.time.setText(clock(self.mic.seconds()))
        db = self.mic.level_db
        self.level.setValue(int(max(0, min(60, db + 60))))
        self.level_text.setText("Paused" if self.mic.paused else ("Sound is good" if db > -45 else "Quiet: move closer"))
        self._check_quality()

    def _check_quality(self) -> None:
        if self.mic is None or self.mic.paused:
            self.quality_banner.setVisible(False)
            return
        if self.mic.seconds() < 2.0:
            return
        now = time.monotonic()
        if now - self._last_quality_check < 1.0:
            return
        self._last_quality_check = now
        if hasattr(self.mic, "recent_audio"):
            recent = self.mic.recent_audio(4.0)
        else:
            recent = self.mic.audio()[-16000 * 4 :]
        q = assess_audio_quality(recent)
        if q.status != "ok":
            self.quality_label.setText(q.message)
            self.quality_banner.setVisible(True)
        else:
            self.quality_banner.setVisible(False)

    def _feed(self) -> None:
        if self._busy or self.mic is None or self.live is None:
            return
        self._busy = True
        source, live = self.mic, self.live

        def work():
            try:
                live.feed_source(source)
                self._bridge.lines.emit(live.lines())
            finally:
                self._busy = False

        threading.Thread(target=work, daemon=True).start()

    def _show_lines(self, lines: list) -> None:
        if self.mic is None:
            return
        bar = self.scroll.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 20
        order = sorted({l.speaker for l in lines})
        for line in lines[self._shown:]:
            row = QHBoxLayout()
            row.addWidget(label(clock(line.start), "helpText"), 0, Qt.AlignmentFlag.AlignTop)
            color = SPEAKER_COLORS[order.index(line.speaker) % len(SPEAKER_COLORS)]
            who = label(speaker_name(line.speaker, {}), bold=True, color=color)
            who.setFixedWidth(84)
            row.addWidget(who, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label(line.text, wrap=True, select=True), 1)
            self.lines.insertLayout(self.lines.count() - 1, row)
        self._shown = len(lines)
        self._speakers(order)
        if at_bottom:
            QTimer.singleShot(50, lambda: bar.setValue(bar.maximum()))

    def _speakers(self, order: list) -> None:
        clear(self.speakers_card.box)
        self.speakers_card.box.addWidget(label("Who is talking", size=14, bold=True))
        if not order:
            self.speakers_card.box.addWidget(label("Voices are told apart as people talk.", "helpText", wrap=True))
        for i, s in enumerate(order):
            row = QHBoxLayout()
            row.addWidget(dot(SPEAKER_COLORS[i % len(SPEAKER_COLORS)], 9))
            row.addWidget(label(speaker_name(s, {}), bold=True))
            row.addStretch()
            self.speakers_card.box.addLayout(row)
        if order:
            self.speakers_card.box.addWidget(label("You can name them on the notes page.", "helpText", wrap=True))

    def _mark(self) -> None:
        if self.mic is not None:
            self.marks.append(round(self.mic.seconds(), 1))
            self.mark_btn.setText(f"Marked ({len(self.marks)})")

    def _pause(self) -> None:
        if self.mic is None:
            return
        self.mic.paused = not self.mic.paused
        self.pause_btn.setText("Resume" if self.mic.paused else "Pause")
        self.pause_btn.setIcon(icons.icon("play" if self.mic.paused else "pause", size=15))

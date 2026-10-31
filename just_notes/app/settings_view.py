"""Settings with a sub-navigation rail, like Just Talk's. Only settings that do something are shown;
the rest of the design (call audio, cloud AI, voice training) appears when it is built."""

from __future__ import annotations

import subprocess
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..paths import app_data_dir, model_home
from ..notes.apple_fm import APPLE_MODEL_NAME, is_apple_fm_available
from ..settings import NOTES_MODEL_PREFERENCE
from . import icons
from .widgets import Card, button, clear, dot, eyebrow, label

VERSION = "0.1.0"


def _row(title: str, control, help_text: str = "") -> QWidget:
    w = QWidget()
    grid = QHBoxLayout(w)
    grid.setContentsMargins(0, 10, 0, 10)
    left = label(title, wrap=True)
    left.setFixedWidth(200)
    left.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
    grid.addWidget(left)
    right = QVBoxLayout()
    right.setSpacing(4)
    if isinstance(control, QWidget):
        right.addWidget(control, 0, Qt.AlignmentFlag.AlignLeft)
    else:
        right.addLayout(control)
    if help_text:
        right.addWidget(label(help_text, "helpText", wrap=True))
    grid.addLayout(right, 1)
    return w


def _status(text: str, ok: bool = True) -> QWidget:
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(dot("#10B981" if ok else "#F59E0B", 7))
    row.addWidget(label(text))
    row.addStretch()
    return w


def _size(path: Path) -> str:
    if path.is_dir():
        total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    else:
        total = path.stat().st_size
    return f"{total / 1e9:.1f} GB" if total >= 1e9 else f"{total / 1e6:.0f} MB"


class SettingsPage(QWidget):
    appearance_changed = Signal(str)

    def __init__(self, settings, engines):
        super().__init__()
        self.settings, self.engines = settings, engines
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        rail = QWidget()
        rail.setObjectName("sidebar")
        rail.setFixedWidth(212)
        rbox = QVBoxLayout(rail)
        rbox.setContentsMargins(10, 16, 10, 14)
        rbox.setSpacing(2)
        rbox.addWidget(label("Settings", size=18, bold=True))
        rbox.addSpacing(8)
        self.stack = QStackedWidget()
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        sections = [
            ("App", [("General", "home", self._general)]),
            ("Recording", [
                ("Microphone and calls", "mic", self._audio),
                ("Voice profile", "soundwave", self._voice_profile),
                ("Languages and speech", "language", self._languages),
            ]),
            ("Notes", [("Note writing", "sparkles", self._writing), ("Privacy", "lock", self._privacy)]),
            ("Models", [("Downloads", "memory", self._downloads)]),
            ("", [("About", "refresh", self._about)]),
        ]
        for group_title, items in sections:
            if group_title:
                rbox.addSpacing(6)
                rbox.addWidget(eyebrow(group_title))
            for title, icon_name, build in items:
                b = QPushButton("  " + title)
                b.setObjectName("subnavBtn")
                b.setCheckable(True)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setIcon(icons.icon(icon_name, size=15))
                b.setIconSize(QSize(15, 15))
                index = self.stack.count()
                self.stack.addWidget(self._page(title, build))
                b.clicked.connect(lambda _=False, i=index: self.stack.setCurrentIndex(i))
                self.group.addButton(b, index)
                rbox.addWidget(b)
        rbox.addStretch()
        self.group.button(0).setChecked(True)
        outer.addWidget(rail)
        line = QFrame()
        line.setObjectName("hairline")
        line.setFixedWidth(1)
        outer.addWidget(line)
        outer.addWidget(self.stack, 1)

    def show_section(self, title: str) -> None:
        for b in self.group.buttons():
            if b.text().strip() == title:
                b.click()

    def _page(self, title: str, build) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        box = QVBoxLayout(body)
        box.setContentsMargins(32, 26, 32, 32)
        box.setSpacing(12)
        box.addWidget(label(title, size=18, bold=True))
        box.addWidget(label("Changes save on their own.", "helpText"))
        build(box)
        box.addStretch()
        scroll.setWidget(body)
        return scroll

    def _save(self, **changes) -> None:
        for k, v in changes.items():
            setattr(self.settings, k, v)
        self.settings.save()

    def _combo(self, options, current, on_change) -> QComboBox:
        c = QComboBox()
        for key, text in options:
            c.addItem(text, key)
        keys = [k for k, _ in options]
        if current in keys:
            c.setCurrentIndex(keys.index(current))
        c.currentIndexChanged.connect(lambda i: on_change(c.itemData(i)))
        return c

    # ── Sections ───────────────────────────────────────────────────────────

    def _general(self, box) -> None:
        card = Card()
        card.box.addWidget(_row("Appearance", self._combo([("system", "Same as macOS"), ("light", "Light"), ("dark", "Dark")],
                                                          self.settings.appearance,
                                                          lambda v: (self._save(appearance=v), self.appearance_changed.emit(v)))))
        card.box.addWidget(_row("Your library", button("Show in Finder", on_click=lambda: subprocess.run(["open", str(app_data_dir())])),
                                "Notes, transcripts and recordings are kept in this folder on this Mac."))
        box.addWidget(card)

    def _audio(self, box) -> None:
        card = Card()
        try:
            from ..recorder import input_devices

            devices = input_devices()
        except Exception:
            devices = []
        card.box.addWidget(_row("Microphone", label(devices[0] if devices else "No microphone found"),
                                "Just Notes uses the microphone macOS is set to use."))
        from ..audio.call_recorder import is_call_audio_available
        has_call = is_call_audio_available()
        card.box.addWidget(_row("Online calls", _status("ScreenCaptureKit ready" if has_call else "Not available", ok=has_call),
                                "Captures Zoom, Google Meet or Teams meeting audio in sync with the room microphone."))
        card.box.addWidget(_row("Keep the audio", self._combo([("always", "With each note"), ("never", "Delete once notes are written")],
                                                              self.settings.keep_audio, lambda v: self._save(keep_audio=v)),
                                "With the audio kept, tapping a time in the notes plays that moment."))
        box.addWidget(card)

    def _voice_profile(self, box) -> None:
        card = Card()
        self._populate_voice_card(card)
        box.addWidget(card)

    def _play_clip(self, path: Path) -> None:
        try:
            import sounddevice as sd
            from ..audio.voice_profile import read_take_wav
            audio = read_take_wav(path)
            if audio is not None and len(audio) > 0:
                sd.stop()
                sd.play(audio, samplerate=16000)
        except Exception:
            pass

    def hideEvent(self, event) -> None:
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        super().hideEvent(event)

    def _populate_voice_card(self, card: Card) -> None:
        from ..audio.voice_profile import ENROLLMENT_PHRASES, VoiceProfile

        clear(card.box)
        profile = VoiceProfile.load()

        if profile:
            card.box.addWidget(
                _row("Enrolled voice", _status(f"Active · {profile.name}"),
                     f"Consistency {profile.consistency:.2f} · Match threshold {profile.threshold:.2f}")
            )
            takes_box = QHBoxLayout()
            takes_box.setSpacing(8)
            for phrase in ENROLLMENT_PHRASES:
                pid = phrase["id"]
                p_path = profile.clip_path(pid)
                if p_path and p_path.exists():
                    p_btn = QPushButton(phrase["title"])
                    p_btn.setObjectName("chipBtn")
                    p_btn.setIcon(icons.icon("volume", size=13))
                    p_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    p_btn.clicked.connect(lambda _=False, path=p_path: self._play_clip(path))
                    takes_box.addWidget(p_btn)
            takes_box.addStretch()
            card.box.addWidget(_row("Reference takes", takes_box, "Click any phrase to hear the enrolled reference take."))

            btn_box = QHBoxLayout()
            btn_box.setSpacing(10)
            re_enroll = button("Re-enroll voice", on_click=lambda: self._open_enrollment(card))
            btn_box.addWidget(re_enroll)

            del_btn = QPushButton("Delete profile")
            del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            del_btn.setStyleSheet("color: #DC2626; border: 1px solid rgba(220,38,38,0.3); border-radius: 6px; padding: 4px 10px;")

            def _delete():
                VoiceProfile.delete()
                self._populate_voice_card(card)

            del_btn.clicked.connect(_delete)
            btn_box.addWidget(del_btn)
            btn_box.addStretch()
            card.box.addWidget(_row("Actions", btn_box))
        else:
            card.box.addWidget(
                _row("Enrolled voice", _status("Not enrolled yet", ok=False),
                     "Enroll your voice in ~30 seconds across 3 short phrases (English, Nepali, mixed).")
            )
            card.box.addWidget(
                _row("What this does", label(
                    "Just Notes will recognize your voice in meetings, label your turns with your name, "
                    "and clean edge click artifacts automatically.", wrap=True))
            )
            enroll_btn = button("Enroll your voice", on_click=lambda: self._open_enrollment(card))
            card.box.addWidget(_row("Action", enroll_btn))

    def _open_enrollment(self, card: Card) -> None:
        from .voice_enroll_dialog import VoiceEnrollDialog

        _, _, recognizer = self.engines.get()
        dlg = VoiceEnrollDialog(recognizer=recognizer, parent=self)
        dlg.enrolled.connect(lambda _: self._populate_voice_card(card))
        dlg.exec()

    def _languages(self, box) -> None:
        card = Card()
        card.box.addWidget(_row("Usual language", self._combo([("mixed", "Nepali and English"), ("ne", "नेपाली only"), ("en", "English only")],
                                                              self.settings.language, lambda v: self._save(language=v))))
        nepali, english = self.engines.names()
        card.box.addWidget(_row("Nepali speech", _status(nepali or "Kriti not found", bool(nepali)),
                                "Kriti, on this Mac. Shared with Just Talk, not downloaded twice."))
        card.box.addWidget(_row("English speech", _status(english or "Not available", bool(english)),
                                "Apple speech in the Mac app. Run from source, Whisper stands in."))
        card.box.addWidget(_row("Who said what", _status("Speaker voices (CAM++), on this Mac"),
                                "Voices are told apart as people talk. Name them on the notes page."))
        box.addWidget(card)

    def _writing(self, box) -> None:
        card = Card()
        folder_models = []
        for name in NOTES_MODEL_PREFERENCE:
            path = model_home(f"local-ai/{name}") / "local-ai" / name
            if path.exists():
                folder_models.append((name, name.replace(".gguf", "").replace("-", " ")))
        options = [("", "Best available (picked from tests)")]
        if is_apple_fm_available():
            options.append((APPLE_MODEL_NAME, "Apple Intelligence (macOS built-in, 0 MB)"))
        options.extend(folder_models)
        card.box.addWidget(_row("Notes model", self._combo(options, self.settings.notes_model, lambda v: self._save(notes_model=v)),
                                "Runs on this Mac. Which model writes the best notes is being measured on real meetings."))
        card.box.addWidget(_row("Notes include", label("A short summary, decisions, action items (who, what, by when) and key points")))
        card.box.addWidget(_row("How notes read", label("Notes keep what was said and never flip a \"not\". Plain sentences, "
                                                        "no dashes or semicolons, no filler.", wrap=True)))
        box.addWidget(card)

    def _privacy(self, box) -> None:
        card = Card()
        row = QHBoxLayout()
        lock = QLabel()
        lock.setPixmap(icons.pixmap("lock", color="#10B981", size=20))
        row.addWidget(lock, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.addWidget(label("Everything stays on this Mac", bold=True))
        text.addWidget(label("Audio, transcripts and notes are kept here and nothing is sent anywhere. "
                             "Just Notes has no cloud features.", "helpText", wrap=True))
        row.addLayout(text, 1)
        card.box.addLayout(row)
        box.addWidget(card)

    def _downloads(self, box) -> None:
        card = Card()
        items = [("Nepali speech (Kriti)", "kriti-onnx-v1"), ("Speaker voices (CAM++)", "wespeaker/voxceleb_CAM++.onnx"),
                 ("English speech (Whisper small.en)", "small.en")]
        items += [(f"Notes model: {n.replace('.gguf', '')}", f"local-ai/{n}") for n in NOTES_MODEL_PREFERENCE]
        for title, rel in items:
            path = model_home(rel) / rel
            row = QHBoxLayout()
            row.setContentsMargins(0, 6, 0, 6)
            row.addWidget(label(title), 1)
            row.addWidget(_status(f"Ready · {_size(path)}" if path.exists() else "Not on this Mac", path.exists()))
            card.box.addLayout(row)
        box.addWidget(card)
        box.addWidget(label("Models are read from Just Notes' own folder first, then from Just Talk's, so shared models "
                            "are never downloaded twice.", "helpText", wrap=True))

    def _about(self, box) -> None:
        card = Card()
        card.box.addWidget(_row("Version", label(VERSION)))
        card.box.addWidget(_row("Works with", label("Just Talk: the same speech engines and models")))
        box.addWidget(card)

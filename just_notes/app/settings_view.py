"""Settings with a sub-navigation rail, like Just Talk's. Only settings that do something are shown;
the rest of the design (call audio, cloud AI, voice training) appears when it is built."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from .. import contribute
from ..mcp_server import claude_mcp_config
from ..paths import app_data_dir, model_home
from ..notes.apple_fm import APPLE_MODEL_NAME, is_apple_fm_available
from ..settings import (DEFAULT_CLOUD_API_BASE, DEFAULT_CLOUD_MODEL, NOTES_MODEL_PREFERENCE,
                        load_cloud_api_key, save_cloud_api_key)
from . import icons
from .widgets import Card, button, clear, dot, eyebrow, label

VERSION = "1.0.0"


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


def _clear_layout_immediate(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
        elif item.layout() is not None:
            _clear_layout_immediate(item.layout())


def _render_shared_items(target_layout: QVBoxLayout, error_label: QLabel, on_changed=None) -> list:
    """Render `list_shared_items()` rows with per-item Delete buttons into `target_layout`."""
    _clear_layout_immediate(target_layout)
    items = contribute.list_shared_items()
    if not items:
        target_layout.addWidget(label("No items shared yet.", "helpText"))
        return items

    for item in reversed(items):
        item_id = str(item.get("id") or "")
        row_card = Card("surfaceRaised", spacing=4)
        top = QHBoxLayout()
        speaker = str(item.get("speaker") or "Speaker")
        repo = str(item.get("repo_id") or "")
        kind = "Text + audio" if item.get("include_audio") else "Text only"
        meta = " · ".join(part for part in (speaker, kind, repo) if part)
        top.addWidget(label(meta, "helpText", bold=True), 1)
        del_btn = QPushButton("Delete")
        del_btn.setObjectName("chipBtn")
        del_btn.setProperty("shared_item_id", item_id)
        del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        del_btn.setStyleSheet("color: #DC2626; border: 1px solid rgba(220,38,38,0.3); border-radius: 6px; padding: 3px 10px;")

        def _delete(_=False, iid=item_id):
            error_label.setText("")
            error_label.setVisible(False)
            try:
                contribute.delete_shared_item(iid)
            except Exception as exc:
                error_label.setText(str(exc) or "Could not delete shared item.")
                error_label.setVisible(True)
                return
            _render_shared_items(target_layout, error_label, on_changed=on_changed)
            if on_changed is not None:
                on_changed()

        del_btn.clicked.connect(_delete)
        top.addWidget(del_btn)
        row_card.box.addLayout(top)
        preview = str(item.get("text") or "").strip()
        if len(preview) > 160:
            preview = preview[:157] + "..."
        row_card.box.addWidget(label(preview, wrap=True))
        target_layout.addWidget(row_card)
    return items


class SharedItemsDialog(QDialog):
    """Dialog showing `list_shared_items()` with a Delete button per item."""

    items_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("View & delete shared items")
        self.setMinimumWidth(560)
        self.setMinimumHeight(400)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(10)
        outer.addWidget(label("Shared training data items", size=16, bold=True))
        outer.addWidget(label(
            "Deleting an item removes it from your private Hugging Face dataset repository and from your local share log.",
            "helpText",
            wrap=True,
        ))

        self.error_label = label("", color="#DC2626", wrap=True)
        self.error_label.setVisible(False)
        outer.addWidget(self.error_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        self.list_layout = QVBoxLayout(container)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(8)
        scroll.setWidget(container)
        outer.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(button("Close", on_click=self.accept))
        outer.addLayout(footer)

        self.refresh()

    def refresh(self) -> None:
        _render_shared_items(self.list_layout, self.error_label, on_changed=self.items_changed.emit)


class SettingsPage(QWidget):
    appearance_changed = Signal(str)
    mcp_changed = Signal(bool, int)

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
            ("Notes", [
                ("Note writing", "sparkles", self._writing),
                ("Privacy", "lock", self._privacy),
                ("Training data (opt-in)", "flag", self._training_data),
            ]),
            ("Integrations", [("Local MCP", "terminal", self._mcp)]),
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
        card.box.addWidget(_row("Appearance", self._combo([("system", "Same as system"), ("light", "Light"), ("dark", "Dark")],
                                                          self.settings.appearance,
                                                          lambda v: (self._save(appearance=v), self.appearance_changed.emit(v)))))
        open_label = "Show in Finder" if sys.platform == "darwin" else "Open data folder"
        card.box.addWidget(_row("Your library", button(open_label, on_click=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(app_data_dir())))),
                                "Notes, transcripts and recordings are kept in this folder on this device."))
        box.addWidget(card)

    def _audio(self, box) -> None:
        card = Card()
        try:
            from ..recorder import input_devices

            devices = input_devices()
        except Exception:
            devices = []
        card.box.addWidget(_row("Microphone", label(devices[0] if devices else "No microphone found"),
                                "Just Notes uses your system default microphone."))
        from ..audio.call_recorder import is_call_audio_available
        has_call = is_call_audio_available()
        call_ready = (
            "ScreenCaptureKit ready" if sys.platform == "darwin"
            else ("System loopback ready" if sys.platform == "win32" else "System call audio ready")
        )
        card.box.addWidget(_row("Online calls", _status(call_ready if has_call else "Not available", ok=has_call),
                                "Captures Zoom, Google Meet or Teams meeting audio in sync with the room microphone."))
        card.box.addWidget(_row("Keep the audio", self._combo([("always", "With each note"), ("never", "Delete once notes are written")],
                                                              self.settings.keep_audio, lambda v: self._save(keep_audio=v)),
                                "With the audio kept, tapping a time in the notes plays that moment."))
        box.addWidget(card)

    def _voice_profile(self, box) -> None:
        card = Card()
        self._populate_voice_card(card)
        box.addWidget(card)

        team_card = Card()
        self._populate_team_card(team_card)
        box.addWidget(team_card)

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

    def _populate_team_card(self, card: Card) -> None:
        from ..audio.voice_profile import delete_team_voiceprint, list_team_voiceprints

        clear(card.box)
        card.box.addWidget(eyebrow("Team voiceprints (~15s enrollment)"))
        card.box.addWidget(label(
            "Enroll teammates once so in-room meetings label them automatically. "
            "If no voice matches confidently, segments stay \"Unknown speaker\"—never guessed.",
            "helpText",
            wrap=True,
        ))
        members = list_team_voiceprints()
        if not members:
            card.box.addWidget(_row("Team members", label("None enrolled yet.", "helpText")))
        else:
            for tv in members:
                row = QHBoxLayout()
                row.setContentsMargins(0, 4, 0, 4)
                row.addWidget(dot("#10B981", 8))
                info = f"{tv.name}" + (f" · {tv.duration_sec:.0f}s" if tv.duration_sec else "")
                row.addWidget(label(info, bold=True))
                row.addStretch()
                rm = QPushButton("Remove")
                rm.setObjectName("chipBtn")
                rm.setCursor(Qt.CursorShape.PointingHandCursor)
                rm.clicked.connect(lambda _=False, n=tv.name: (delete_team_voiceprint(n), self._populate_team_card(card)))
                row.addWidget(rm)
                card.box.addLayout(row)

        add_btn = button("Add team member (~15s)", on_click=lambda: self._open_team_enrollment(card))
        card.box.addWidget(_row("Enroll", add_btn))

    def _open_team_enrollment(self, card: Card) -> None:
        from .voice_enroll_dialog import TeamEnrollDialog

        _, _, recognizer = self.engines.get()
        dlg = TeamEnrollDialog(recognizer=recognizer, parent=self)
        dlg.enrolled.connect(lambda _: self._populate_team_card(card))
        dlg.exec()

    def _languages(self, box) -> None:
        card = Card()
        card.box.addWidget(_row("Usual language", self._combo([("mixed", "Nepali and English"), ("ne", "नेपाली only"), ("en", "English only")],
                                                              self.settings.language, lambda v: self._save(language=v))))
        nepali, english = self.engines.names()
        card.box.addWidget(_row("Nepali speech", _status(nepali or "Kriti not found", bool(nepali)),
                                "Kriti, on this device. Shared with Just Talk, not downloaded twice."))
        card.box.addWidget(_row("English speech", _status(english or "Not available", bool(english)),
                                "Apple speech in the macOS app; Whisper stands in when running from source or on Windows/Linux."))
        card.box.addWidget(_row("Who said what", _status("Speaker voices (CAM++), on this device"),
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
                                "Runs on this device unless Cloud LLM is enabled below."))
        card.box.addWidget(_row("Notes include", label("A short summary, decisions, action items (who, what, by when) and key points")))
        card.box.addWidget(_row("How notes read", label("Notes keep what was said and never flip a \"not\". Plain sentences, "
                                                        "no dashes or semicolons, no filler.", wrap=True)))
        box.addWidget(card)

        glossary_card = Card()
        glossary_card.box.addWidget(eyebrow("Custom glossary"))
        glossary_edit = QPlainTextEdit(self.settings.names_and_words or "")
        glossary_edit.setPlaceholderText("Wispr Flow\nGraph API\nJust Notes\nSahas, Sita, Ram")
        glossary_edit.setFixedHeight(96)
        glossary_edit.setMinimumWidth(340)
        glossary_edit.textChanged.connect(lambda: self._save(names_and_words=glossary_edit.toPlainText()))
        glossary_card.box.addWidget(_row(
            "Names & terms",
            glossary_edit,
            "Product names, APIs (e.g. Graph API, Wispr Flow), and team member names—one per line or comma-separated. "
            "Fed to the notes prompt so speech errors don't mangle them.",
        ))
        box.addWidget(glossary_card)

        cloud = Card()
        cloud.box.addWidget(eyebrow("Cloud LLM (optional)"))
        warn = Card("surfaceRaised")
        warn.box.addWidget(label(
            "Warning: When Cloud LLM is turned on, your full meeting transcript leaves this device and is sent "
            "to the API endpoint below. Meetings can hold company secrets, so check that your company is fine "
            "with that API. Local Qwen + on-device notes are used automatically as an offline fallback.",
            "helpText",
            wrap=True,
        ))
        cloud.box.addWidget(warn)

        cloud_toggle = QCheckBox("Use OpenAI-compatible cloud LLM for final notes (off by default)")
        cloud_toggle.setChecked(bool(self.settings.cloud_ai))

        base_edit = QLineEdit(self.settings.cloud_api_base or DEFAULT_CLOUD_API_BASE)
        base_edit.setPlaceholderText(DEFAULT_CLOUD_API_BASE)
        base_edit.setMinimumWidth(340)
        base_edit.editingFinished.connect(
            lambda: self._save(cloud_api_base=base_edit.text().strip() or DEFAULT_CLOUD_API_BASE)
        )

        model_edit = QLineEdit(self.settings.cloud_model or DEFAULT_CLOUD_MODEL)
        model_edit.setPlaceholderText(DEFAULT_CLOUD_MODEL)
        model_edit.setMinimumWidth(340)
        model_edit.editingFinished.connect(
            lambda: self._save(cloud_model=model_edit.text().strip() or DEFAULT_CLOUD_MODEL)
        )

        key_edit = QLineEdit(load_cloud_api_key())
        key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        key_edit.setPlaceholderText("sk-...")
        key_edit.setMinimumWidth(340)
        key_status = label("Stored with owner-only permissions (0600) on this device.", "helpText")

        def _save_key():
            save_cloud_api_key(key_edit.text())
            has_key = bool(key_edit.text().strip())
            key_status.setText(
                "Saved with owner-only permissions (0600)." if has_key else "API key cleared."
            )

        key_edit.editingFinished.connect(_save_key)

        def _toggle_cloud(checked: bool):
            self._save(cloud_ai=checked)
            self._refresh_privacy()

        cloud_toggle.toggled.connect(_toggle_cloud)
        cloud.box.addWidget(_row("Cloud notes", cloud_toggle,
                                 "Sends the whole mixed transcript at once instead of 40-word local chunks."))
        cloud.box.addWidget(_row("API base URL", base_edit,
                                 "OpenAI or any OpenAI-compatible /v1 endpoint."))
        cloud.box.addWidget(_row("Model name", model_edit,
                                 "For example: gpt-4o-mini, gpt-4o, or claude/gemini via a compatible proxy."))
        cloud.box.addWidget(_row("API key", key_edit))
        cloud.box.addWidget(_row("", key_status))
        box.addWidget(cloud)

    def _refresh_privacy(self) -> None:
        if not hasattr(self, "_privacy_title") or not hasattr(self, "_privacy_body"):
            return
        if self.settings.cloud_ai:
            self._privacy_title.setText("Cloud LLM is enabled for final notes")
            self._privacy_body.setText(
                "Audio stays on this device, and speech recognition still runs locally. When writing final notes, "
                "the transcript is sent to your configured OpenAI-compatible API. Meetings can hold company secrets, "
                "so verify your company approves that API. Turn off Cloud LLM in Note writing to keep 100% offline."
            )
            self._privacy_lock.setPixmap(icons.pixmap("lock", color="#F59E0B", size=20))
        else:
            self._privacy_title.setText("Everything stays on this device")
            self._privacy_body.setText(
                "Audio, transcripts and notes are kept here and nothing is sent anywhere while Cloud LLM is off."
            )
            self._privacy_lock.setPixmap(icons.pixmap("lock", color="#10B981", size=20))

    def _privacy(self, box) -> None:
        card = Card()
        row = QHBoxLayout()
        self._privacy_lock = QLabel()
        row.addWidget(self._privacy_lock, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        self._privacy_title = label("", bold=True)
        self._privacy_body = label("", "helpText", wrap=True)
        text.addWidget(self._privacy_title)
        text.addWidget(self._privacy_body)
        row.addLayout(text, 1)
        card.box.addLayout(row)
        box.addWidget(card)
        self._refresh_privacy()

    def _refresh_shared_items_card(self) -> None:
        if not hasattr(self, "_shared_list_layout"):
            return
        items = _render_shared_items(self._shared_list_layout, self._shared_error_label)
        if hasattr(self, "_shared_summary_label"):
            count = len(items)
            self._shared_summary_label.setText(
                f"{count} shared item(s) recorded locally." if count else "No shared items recorded."
            )

    def _open_shared_items_dialog(self) -> None:
        dlg = SharedItemsDialog(self)
        dlg.items_changed.connect(self._refresh_shared_items_card)
        dlg.exec()
        self._refresh_shared_items_card()

    def _training_data(self, box) -> None:
        card = Card()
        card.box.addWidget(eyebrow("Training data (opt-in)"))

        info = Card("surfaceRaised")
        info.box.addWidget(label(
            "Off by default · Nothing is ever uploaded automatically in the background. "
            "When enabled, you can manually open 'Contribute…' on a note, inspect and edit PII-redacted text "
            "(names, emails, phone numbers, and numbers replaced with placeholders), and upload only what you select "
            "to your own private Hugging Face dataset. Speaker voiceprints and embeddings are never shared.",
            "helpText",
            wrap=True,
        ))
        card.box.addWidget(info)

        self.contribute_consent_check = QCheckBox(
            "I understand and consent to manually reviewing and uploading redacted items to my private dataset"
        )
        self.contribute_consent_check.setChecked(bool(self.settings.contribute_consent_confirmed))

        self.contribute_enable_check = QCheckBox("Enable 'Contribute…' button on notes (off by default)")
        self.contribute_enable_check.setChecked(
            bool(self.settings.contribute_enabled) and bool(self.settings.contribute_consent_confirmed)
        )
        self.contribute_enable_check.setEnabled(bool(self.settings.contribute_consent_confirmed))

        def _on_consent(checked: bool) -> None:
            if checked:
                self.contribute_enable_check.setEnabled(True)
                self._save(contribute_consent_confirmed=True)
            else:
                self.contribute_enable_check.blockSignals(True)
                self.contribute_enable_check.setChecked(False)
                self.contribute_enable_check.blockSignals(False)
                self.contribute_enable_check.setEnabled(False)
                self._save(contribute_consent_confirmed=False, contribute_enabled=False)

        def _on_enable(checked: bool) -> None:
            if checked and not self.contribute_consent_check.isChecked():
                self.contribute_enable_check.blockSignals(True)
                self.contribute_enable_check.setChecked(False)
                self.contribute_enable_check.blockSignals(False)
                self._save(contribute_enabled=False)
                return
            self._save(contribute_enabled=bool(checked))

        self.contribute_consent_check.toggled.connect(_on_consent)
        self.contribute_enable_check.toggled.connect(_on_enable)

        self.contribute_repo_edit = QLineEdit(self.settings.contribute_repo_id or "")
        self.contribute_repo_edit.setPlaceholderText("SahasBelbase/justnotes-private-data")
        self.contribute_repo_edit.setMinimumWidth(340)
        self.contribute_repo_edit.textChanged.connect(
            lambda txt: self._save(contribute_repo_id=txt.strip())
        )
        self.contribute_repo_edit.editingFinished.connect(
            lambda: self._save(contribute_repo_id=self.contribute_repo_edit.text().strip())
        )

        self.contribute_token_edit = QLineEdit(contribute.load_contribute_token())
        self.contribute_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.contribute_token_edit.setPlaceholderText("hf_...")
        self.contribute_token_edit.setMinimumWidth(340)
        self.contribute_token_status = label(
            "Stored with owner-only permissions (0600) on this device."
            if self.contribute_token_edit.text().strip()
            else "Not set. Stored with owner-only permissions (0600) on this device.",
            "helpText",
        )

        def _save_token() -> None:
            val = self.contribute_token_edit.text()
            contribute.save_contribute_token(val)
            has_token = bool(val.strip())
            self.contribute_token_status.setText(
                "Saved with owner-only permissions (0600)." if has_token else "Hugging Face token cleared."
            )

        self.contribute_token_edit.textChanged.connect(lambda _txt: _save_token())
        self.contribute_token_edit.editingFinished.connect(_save_token)

        card.box.addWidget(_row("Consent", self.contribute_consent_check,
                                "Explicit consent is required before enabling contribution."))
        card.box.addWidget(_row("Contribute", self.contribute_enable_check,
                                "Only adds a manual review button on notes; never uploads automatically."))
        card.box.addWidget(_row("Private HF dataset", self.contribute_repo_edit,
                                "Private Hugging Face dataset repo ID (e.g. SahasBelbase/justnotes-private-data)."))
        card.box.addWidget(_row("HF token", self.contribute_token_edit))
        card.box.addWidget(_row("", self.contribute_token_status))
        box.addWidget(card)

        shared_card = Card()
        shared_card.box.addWidget(eyebrow("View & delete shared items"))
        self._shared_summary_label = label("", "helpText", wrap=True)
        shared_card.box.addWidget(self._shared_summary_label)

        actions_row = QHBoxLayout()
        self.view_shared_btn = button("View & delete shared items…", on_click=self._open_shared_items_dialog)
        actions_row.addWidget(self.view_shared_btn)
        actions_row.addWidget(button("Refresh", icon="refresh", on_click=self._refresh_shared_items_card))
        actions_row.addStretch()
        shared_card.box.addLayout(actions_row)

        self._shared_error_label = label("", color="#DC2626", wrap=True)
        self._shared_error_label.setVisible(False)
        shared_card.box.addWidget(self._shared_error_label)

        shared_list_widget = QWidget()
        self._shared_list_layout = QVBoxLayout(shared_list_widget)
        self._shared_list_layout.setContentsMargins(0, 4, 0, 0)
        self._shared_list_layout.setSpacing(6)
        shared_card.box.addWidget(shared_list_widget)
        box.addWidget(shared_card)
        self._refresh_shared_items_card()

    def _mcp(self, box) -> None:
        card = Card()
        card.box.addWidget(eyebrow("Local-only MCP server"))
        note = Card("surfaceRaised")
        note.box.addWidget(label(
            "Local only · Off by default · Nothing leaves this machine. When turned on, Just Notes listens "
            "strictly on 127.0.0.1 so a local Claude client on this computer can read your own meeting notes.",
            "helpText",
            wrap=True,
        ))
        card.box.addWidget(note)

        port_spin = QSpinBox()
        port_spin.setRange(1024, 65535)
        port_spin.setValue(int(self.settings.mcp_port or 8765))

        toggle = QCheckBox("Run local MCP server (off by default)")
        toggle.setChecked(bool(self.settings.mcp_enabled))

        status_row = QWidget()
        s_lay = QHBoxLayout(status_row)
        s_lay.setContentsMargins(0, 0, 0, 0)
        mcp_dot = dot("#10B981" if self.settings.mcp_enabled else "#F59E0B", 7)
        mcp_status = label("", wrap=True)
        s_lay.addWidget(mcp_dot)
        s_lay.addWidget(mcp_status)
        s_lay.addStretch()

        config_box = QPlainTextEdit()
        config_box.setReadOnly(True)
        config_box.setFixedHeight(130)
        config_box.setStyleSheet("font-family: 'JetBrains Mono', monospace; font-size: 12px;")

        def _refresh_mcp_ui():
            enabled = bool(self.settings.mcp_enabled)
            port = int(self.settings.mcp_port or 8765)
            mcp_dot.setStyleSheet(f"background: {'#10B981' if enabled else '#F59E0B'}; border-radius: 3px;")
            mcp_status.setText(f"Listening on http://127.0.0.1:{port}/mcp" if enabled else "Stopped (off)")
            config_box.setPlainText(claude_mcp_config(port))

        def _on_toggle(checked: bool):
            port = int(port_spin.value())
            self._save(mcp_enabled=checked, mcp_port=port)
            _refresh_mcp_ui()
            self.mcp_changed.emit(checked, port)

        def _on_port(val: int):
            self._save(mcp_port=int(val))
            _refresh_mcp_ui()
            if self.settings.mcp_enabled:
                self.mcp_changed.emit(True, int(val))

        toggle.toggled.connect(_on_toggle)
        port_spin.valueChanged.connect(_on_port)

        copy_btn = button("Copy Claude config", icon="copy")

        def _copy_cfg():
            QGuiApplication.clipboard().setText(config_box.toPlainText())
            copy_btn.setText("Copied!")
            QTimer.singleShot(2000, lambda: copy_btn.setText("Copy Claude config"))

        copy_btn.clicked.connect(_copy_cfg)

        card.box.addWidget(_row("Enable", toggle))
        card.box.addWidget(_row("Loopback port", port_spin, "Bound strictly to 127.0.0.1 (never accessible over the network)."))
        card.box.addWidget(_row("Status", status_row))
        card.box.addWidget(_row("Claude config", config_box,
                                "Paste this into your Claude MCP config (~/.claude.json or Claude Desktop config)."))
        card.box.addWidget(_row("", copy_btn))
        box.addWidget(card)
        _refresh_mcp_ui()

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
            row.addWidget(_status(f"Ready · {_size(path)}" if path.exists() else "Not downloaded", path.exists()))
            card.box.addLayout(row)
        box.addWidget(card)
        box.addWidget(label("Models are read from Just Notes' own folder first, then from Just Talk's, so shared models "
                            "are never downloaded twice.", "helpText", wrap=True))

    def _about(self, box) -> None:
        card = Card()
        card.box.addWidget(_row("Version", label(VERSION)))
        card.box.addWidget(_row("Works with", label("Just Talk: the same speech engines and models")))
        box.addWidget(card)

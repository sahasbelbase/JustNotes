"""One meeting or memo: the notes beside the transcript. Every note shows the time it came from, and
tapping a time plays the recording from there, so anything important can be checked by ear."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .. import contribute
from ..audio.diarize import OVERLAPPING_LABEL
from ..audio.tts import SpeechSynthesizer, note_to_speech_briefing
from ..audio.voice_profile import extract_speaker_embedding_from_note, save_team_voiceprint
from ..live import turns
from ..notes.apple_fm import APPLE_MODEL_NAME
from ..notes.summarize import to_markdown
from ..settings import Settings
from . import icons
from .widgets import (deadline, SPEAKER_COLORS, Card, button, clear, clock, dot, eyebrow, label, lang_chip, seconds, speaker_name,
                      when, with_names)


def time_button(at: str, on_click) -> QPushButton:
    b = QPushButton(at)
    b.setObjectName("chipBtn")
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setToolTip(f"Play from {at}")
    b.setStyleSheet("font-family: 'JetBrains Mono'; color: #2563EB; font-weight: 700;")
    b.clicked.connect(on_click)
    return b


class ContributeDialog(QDialog):
    """Manual review and opt-in upload dialog for redacted training data items."""

    def __init__(self, note: dict, settings: Optional[Settings] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._note = note
        self._settings = settings
        self.upload_result = None
        self.setWindowTitle("Contribute to training data")
        self.setMinimumWidth(620)
        self.setMinimumHeight(520)

        self.items = contribute.build_contribution_items(note, include_audio=False)
        self.item_rows = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(10)

        outer.addWidget(label("Review & edit redacted items before uploading", size=16, bold=True))
        outer.addWidget(label(
            "Nothing is uploaded automatically. Check the items you want to share, edit the redacted text "
            "if anything personal remains, and click 'Upload selected items'. Speaker voiceprints are never included.",
            "helpText",
            wrap=True,
        ))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body_box = QVBoxLayout(body)
        body_box.setContentsMargins(0, 0, 0, 0)
        body_box.setSpacing(8)

        if not self.items:
            body_box.addWidget(label("No transcript items are available to contribute for this note.", "helpText"))
        else:
            for item in self.items:
                item_card = Card("surfaceRaised", spacing=6)
                head = QHBoxLayout()
                cb = QCheckBox(f"{item['speaker']} · {clock(float(item.get('start') or 0.0))}")
                cb.setChecked(True)
                head.addWidget(cb)
                if item.get("lang"):
                    head.addWidget(lang_chip(item["lang"]))
                head.addStretch()
                item_card.box.addLayout(head)

                editor = QPlainTextEdit(item["text"])
                editor.setFixedHeight(64)
                item_card.box.addWidget(editor)
                body_box.addWidget(item_card)
                self.item_rows.append((cb, editor, item))
        body_box.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        audio_card = Card("surfaceRaised", spacing=4)
        self.include_audio_check = QCheckBox("Include audio clips")
        self.include_audio_check.setChecked(False)
        self.audio_warning_label = label(
            "Warning: Audio clips contain the voices of other people in the meeting. Text-only is recommended.",
            color="#B45309",
            wrap=True,
        )
        audio_card.box.addWidget(self.include_audio_check)
        audio_card.box.addWidget(self.audio_warning_label)
        outer.addWidget(audio_card)

        self.status_label = label("", color="#DC2626", wrap=True)
        self.status_label.setVisible(False)
        outer.addWidget(self.status_label)

        footer = QHBoxLayout()
        footer.addStretch()
        self.cancel_btn = button("Cancel", on_click=self.reject)
        self.upload_btn = button("Upload selected items", "primaryBtn", on_click=self._on_upload)
        self.upload_btn.setEnabled(bool(self.item_rows))
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.upload_btn)
        outer.addLayout(footer)

    def _current_settings(self) -> Settings:
        return self._settings if self._settings is not None else Settings.load()

    def _build_payload_items(self, include_audio: bool) -> list[dict]:
        selected = [
            (cb, editor.toPlainText().strip(), item)
            for cb, editor, item in self.item_rows
            if cb.isChecked() and editor.toPlainText().strip()
        ]
        if not selected:
            return []

        if not include_audio:
            payload = []
            for _, edited_text, item in selected:
                clean = {k: v for k, v in item.items() if k != "audio_b64"}
                clean["text"] = edited_text
                clean["include_audio"] = False
                payload.append(clean)
            return payload

        selected_indices = [item["index"] for _, _, item in selected]
        rebuilt = contribute.build_contribution_items(
            self._note,
            selected_indices=selected_indices,
            include_audio=True,
        )
        by_index = {entry["index"]: entry for entry in rebuilt}
        payload = []
        for _, edited_text, orig in selected:
            entry = dict(by_index.get(orig["index"], orig))
            entry["id"] = orig["id"]
            entry["text"] = edited_text
            entry["include_audio"] = True
            payload.append(entry)
        return payload

    def _on_upload(self) -> None:
        self.status_label.setText("")
        self.status_label.setVisible(False)

        settings = self._current_settings()
        if not (settings.contribute_enabled and settings.contribute_consent_confirmed):
            self.status_label.setText("Enable training data contribution and confirm consent in Settings first.")
            self.status_label.setVisible(True)
            return

        repo_id = (settings.contribute_repo_id or "").strip()
        if not repo_id:
            self.status_label.setText("Set your private Hugging Face dataset repo ID in Settings first.")
            self.status_label.setVisible(True)
            return

        token = contribute.load_contribute_token()
        if not token:
            self.status_label.setText("Set your Hugging Face token in Settings first.")
            self.status_label.setVisible(True)
            return

        include_audio = bool(self.include_audio_check.isChecked())
        payload_items = self._build_payload_items(include_audio=include_audio)
        if not payload_items:
            self.status_label.setText("Select at least one non-empty item to upload.")
            self.status_label.setVisible(True)
            return

        try:
            result = contribute.upload_contributions(
                payload_items,
                repo_id,
                token,
                include_audio=include_audio,
            )
        except Exception as exc:
            self.status_label.setText(str(exc) or "Upload failed.")
            self.status_label.setVisible(True)
            return

        # Ensure share log records uploaded items even if upload_contributions is mocked.
        existing_ids = {entry.get("id") for entry in contribute.list_shared_items()}
        recorded = result.get("items") if isinstance(result, dict) else None
        if recorded:
            for rec in recorded:
                if isinstance(rec, dict) and rec.get("id") not in existing_ids:
                    contribute.record_shared_item(rec)
        elif isinstance(result, dict) and result.get("uploaded_count", 0) > 0:
            for item in payload_items:
                if item.get("id") not in existing_ids:
                    contribute.record_shared_item({**item, "repo_id": repo_id})

        self.upload_result = result
        self.accept()


class _NoteBridge(QObject):
    voice_saved = Signal()


class NotePage(QWidget):
    back = Signal()
    rewrite = Signal(int)
    changed = Signal()

    def __init__(self, store, settings: Optional[Settings] = None):
        super().__init__()
        self.store = store
        self._settings = settings
        self.note_id = None
        self.player = None
        self.tts = SpeechSynthesizer()
        self.read_btn = None
        self.contribute_btn = None
        self._pending_save_voice = None  # (speaker_key, new_name)
        self._bridge = _NoteBridge(self)
        self._bridge.voice_saved.connect(self._on_voice_saved)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        self.page = QVBoxLayout(body)
        self.page.setContentsMargins(36, 20, 36, 36)
        self.page.setSpacing(14)

    # ── Audio ──────────────────────────────────────────────────────────────

    def _player(self):
        if self.player is None:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self.player = QMediaPlayer(self)
            self.audio_out = QAudioOutput(self)
            self.player.setAudioOutput(self.audio_out)
            self.player.positionChanged.connect(self._position)
            self.player.playbackStateChanged.connect(lambda _: self._play_icon())
        return self.player

    def play_from(self, at: float, preroll: float = 0.0) -> None:
        self._stop_read_aloud()
        note = self.store.get(self.note_id)
        if not note or not note.get("audio") or not Path(note["audio"]).exists():
            return
        p = self._player()
        if p.source().toLocalFile() != note["audio"]:
            p.setSource(QUrl.fromLocalFile(note["audio"]))
        target_ms = int(max(0.0, at - preroll) * 1000)
        p.setPosition(target_ms)
        p.play()

    def _toggle(self) -> None:
        self._stop_read_aloud()
        p = self._player()
        from PySide6.QtMultimedia import QMediaPlayer

        if p.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            p.pause()
        else:
            self.play_from(p.position() / 1000 if p.position() else 0.0, preroll=0.0)

    def _position(self, ms: int) -> None:
        if hasattr(self, "slider") and not self.slider.isSliderDown():
            self.slider.setValue(ms)
            self.where.setText(f"{clock(ms / 1000)} / {clock(self.duration)}")

    def _play_icon(self) -> None:
        if not hasattr(self, "play_btn") or self.player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.play_btn.setIcon(icons.icon("pause" if playing else "play", color="#FFFFFF", size=14))

    # ── Read Aloud (TTS) ───────────────────────────────────────────────────

    def _toggle_read_aloud(self) -> None:
        if self.tts.is_speaking():
            self._stop_read_aloud()
            return

        if self.player is not None:
            from PySide6.QtMultimedia import QMediaPlayer

            if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self.player.pause()

        note = self.store.get(self.note_id)
        if not note or not note.get("notes"):
            return

        names = note.get("speakers") or {}
        briefing = note_to_speech_briefing(note["notes"], names)
        if not briefing:
            return

        langs = note.get("languages") or ["en"]
        lang = langs[0] if langs else "en"

        ok = self.tts.speak(briefing, lang=lang, on_finish=self._on_read_finish)
        if ok:
            self._update_read_btn(is_speaking=True)

    def _stop_read_aloud(self) -> None:
        if hasattr(self, "tts") and self.tts:
            self.tts.stop()
        self._update_read_btn(is_speaking=False)

    def _on_read_finish(self) -> None:
        self._update_read_btn(is_speaking=False)

    def _update_read_btn(self, is_speaking: bool) -> None:
        if getattr(self, "read_btn", None) is None:
            return
        if is_speaking:
            self.read_btn.setText("Stop reading")
            self.read_btn.setIcon(icons.icon("stop", color="#EF4444", size=15))
            self.read_btn.setToolTip("Stop reading aloud")
        else:
            self.read_btn.setText("Read aloud")
            self.read_btn.setIcon(icons.icon("volume", color=icons.ICON_MUTED, size=15))
            self.read_btn.setToolTip("Read note briefing aloud")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._update_contribute_button()

    def hideEvent(self, event) -> None:
        self._stop_read_aloud()
        super().hideEvent(event)

    def _current_settings(self) -> Settings:
        return self._settings if self._settings is not None else Settings.load()

    def _update_contribute_button(self) -> None:
        if getattr(self, "contribute_btn", None) is None:
            return
        settings = self._current_settings()
        allowed = bool(settings.contribute_enabled and settings.contribute_consent_confirmed)
        self.contribute_btn.setVisible(allowed)
        self.contribute_btn.setEnabled(allowed)

    def _open_contribute(self) -> None:
        settings = self._current_settings()
        if not (settings.contribute_enabled and settings.contribute_consent_confirmed):
            QMessageBox.information(
                self,
                "Training data contribution is off",
                "Enable 'Training data (opt-in)' and confirm consent in Settings before contributing.",
            )
            return
        note = self.store.get(self.note_id) if self.note_id else None
        if not note:
            return
        dlg = ContributeDialog(note, settings=settings, parent=self)
        dlg.exec()

    # ── Page ───────────────────────────────────────────────────────────────

    def show_note(self, note_id: int) -> None:
        if self.player is not None and note_id != self.note_id:
            self.player.stop()
        self._stop_read_aloud()
        self._pending_save_voice = None
        self.note_id = note_id
        self.refresh()

    def refresh(self) -> None:
        note = self.store.get(self.note_id) if self.note_id else None
        clear(self.page)
        if note is None:
            return
        names = note["speakers"] or {}
        self.duration = note["duration"]

        self.page.addWidget(button("All notes", "linkBtn", icon="back", on_click=lambda: (self._stop_read_aloud(), self.back.emit())), 0, Qt.AlignmentFlag.AlignLeft)
        top = QHBoxLayout()
        head = QVBoxLayout()
        head.setSpacing(4)
        title = QLineEdit(note["title"])
        title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent; border: 1px solid transparent; padding: 2px 0;")
        title.editingFinished.connect(lambda: (self.store.update(self.note_id, title=title.text().strip() or note["title"]), self.changed.emit()))
        head.addWidget(title)
        meta = QHBoxLayout()
        meta.setSpacing(8)
        people = ", ".join(speaker_name(s, names) for s in sorted(names))
        meta.addWidget(label(" · ".join(x for x in (when(note["created"]), clock(note["duration"]), people) if x), "helpText"))
        for lang in note["languages"] or []:
            meta.addWidget(lang_chip(lang))
        meta.addStretch()
        head.addLayout(meta)
        top.addLayout(head, 1)
        if note.get("notes"):
            self.read_btn = button("Read aloud", icon="volume", on_click=self._toggle_read_aloud)
            self.read_btn.setToolTip("Read note briefing aloud")
            top.addWidget(self.read_btn, 0, Qt.AlignmentFlag.AlignBottom)
        else:
            self.read_btn = None
        top.addWidget(button("Copy as Markdown", icon="copy", on_click=self._copy), 0, Qt.AlignmentFlag.AlignBottom)
        top.addWidget(button("Export…", icon="download", on_click=self._export), 0, Qt.AlignmentFlag.AlignBottom)
        self.contribute_btn = button("Contribute…", icon="flag", on_click=self._open_contribute)
        self.contribute_btn.setToolTip("Review and manually upload redacted items to your private dataset")
        top.addWidget(self.contribute_btn, 0, Qt.AlignmentFlag.AlignBottom)
        self._update_contribute_button()
        self.page.addLayout(top)

        if note["status"] in ("recording", "transcribing", "writing", "failed", "needs_model"):
            banner = Card("surfaceRaised")
            row = QHBoxLayout()
            text = {"recording": "Still recording.", "transcribing": "Writing the transcript on this device…",
                    "writing": "Writing the notes… The transcript is ready below.",
                    "failed": "The notes couldn't be written. The transcript is safe.",
                    "needs_model": "The transcript is ready. To get a summary, decisions and action items, set up note "
                                   "writing in Settings, then press Write notes."}[note["status"]]
            row.addWidget(label(text, wrap=True), 1)
            if note["status"] in ("failed", "needs_model"):
                row.addWidget(button("Try again" if note["status"] == "failed" else "Write notes", "primaryBtn",
                                     on_click=lambda: self.rewrite.emit(self.note_id)))
            banner.box.addLayout(row)
            self.page.addWidget(banner)

        cols = QHBoxLayout()
        cols.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(12)
        notes = note["notes"]
        if notes:
            self._notes(left, note, notes, names)
        left.addStretch()
        lw = QWidget()
        lw.setLayout(left)
        cols.addWidget(lw, 3, Qt.AlignmentFlag.AlignTop)
        cols.addWidget(self._transcript(note, names), 2, Qt.AlignmentFlag.AlignTop)
        self.page.addLayout(cols)
        self.page.addStretch()

    def _notes(self, left, note, notes, names) -> None:
        if notes.get("main_point"):
            main = Card()
            main.box.addWidget(eyebrow("Main point"))
            main.box.addWidget(label(with_names(notes["main_point"], names), size=17, bold=True, wrap=True, select=True))
            left.addWidget(main)
        summary = Card()
        summary.box.addWidget(eyebrow("Summary"))
        summary.box.addWidget(label(with_names(notes.get("summary", ""), names), size=15, wrap=True, select=True))
        left.addWidget(summary)

        def section(title, items, render):
            if not items:
                return
            card = Card()
            card.box.addWidget(eyebrow(title))
            for i, item in enumerate(items):
                card.box.addLayout(render(i, item))
            left.addWidget(card)

        def plain(icon_name, color):
            def render(i, item):
                row = QHBoxLayout()
                mark = QLabel()
                mark.setPixmap(icons.pixmap(icon_name, color=color, size=15))
                row.addWidget(mark, 0, Qt.AlignmentFlag.AlignTop)
                row.addWidget(label(with_names(item["text"], names), wrap=True, select=True), 1)
                row.addWidget(time_button(item["at"], lambda _=False, a=item["at"]: self.play_from(seconds(a))), 0, Qt.AlignmentFlag.AlignTop)
                return row
            return render

        done = set(note["done_tasks"])

        def task(i, a):
            row = QHBoxLayout()
            tick = QCheckBox()
            tick.setChecked(i in done)
            tick.toggled.connect(lambda on, i=i: (self.store.set_task_done(self.note_id, i, on), self.changed.emit()))
            row.addWidget(tick, 0, Qt.AlignmentFlag.AlignTop)
            text = QVBoxLayout()
            text.setSpacing(0)
            who = with_names(a.get("who") or "", names) or "Not assigned"
            text.addWidget(label(f"<b>{who}</b> {with_names(a['what'], names)}", wrap=True))
            text.addWidget(label(deadline(a.get("when")), "helpText"))
            row.addLayout(text, 1)
            row.addWidget(time_button(a["at"], lambda _=False, at=a["at"]: self.play_from(seconds(at))), 0, Qt.AlignmentFlag.AlignTop)
            return row

        def topic(i, t):
            row = QHBoxLayout()
            row.addWidget(time_button(t["at"], lambda _=False, a=t["at"]: self.play_from(seconds(a))), 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label(with_names(t["title"], names), wrap=True), 1)
            return row

        def number(i, n):
            row = QHBoxLayout()
            text = QVBoxLayout()
            text.setSpacing(0)
            text.addWidget(label(f"<b>{n['value']}</b>", wrap=True))
            text.addWidget(label(f"{speaker_name(n['speaker'], names)}: “{n['text']}”", "helpText", wrap=True, select=True))
            row.addLayout(text, 1)
            row.addWidget(time_button(n["at"], lambda _=False, a=n["at"]: self.play_from(seconds(a))), 0, Qt.AlignmentFlag.AlignTop)
            return row

        section("Topics", notes.get("topics"), topic)
        section("Decisions", notes.get("decisions"), plain("check", "#10B981"))
        section("Action items", notes.get("action_items"), task)
        section("Open questions", notes.get("open_questions"), plain("search", "#F59E0B"))
        section("Next steps and next meeting", notes.get("next_steps"), plain("chevron-right", "#3B82F6"))
        section("Key points", notes.get("key_points"), plain("chevron-right", icons.ICON_MUTED))
        section("Numbers and dates said", notes.get("numbers"), number)
        foot = Card("surfaceRaised")
        row = QHBoxLayout()
        model_name = (note.get("notes_model") or "").strip()
        is_local = (not model_name) or model_name.endswith(".gguf") or model_name == APPLE_MODEL_NAME
        display_model = model_name.replace(".gguf", "") if model_name else ""
        if is_local:
            origin = f"Written on this device{' by ' + display_model if display_model else ''}."
        else:
            origin = f"Written using {display_model}."
        row.addWidget(label(f"{origin} Tap a time to hear that moment and check it.", "helpText", wrap=True), 1)
        row.addWidget(button("Write the notes again", icon="refresh", on_click=lambda: self.rewrite.emit(self.note_id)))
        foot.box.addLayout(row)
        left.addWidget(foot)

    def _transcript(self, note, names) -> QWidget:
        card = Card(spacing=0)
        has_audio = bool(note.get("audio")) and Path(note["audio"]).exists()
        if has_audio:
            bar = Card("surfaceRaised")
            row = QHBoxLayout()
            self.play_btn = QPushButton()
            self.play_btn.setObjectName("primaryBtn")
            self.play_btn.setFixedSize(32, 32)
            self.play_btn.setIcon(icons.icon("play", color="#FFFFFF", size=14))
            self.play_btn.setToolTip("Play or pause")
            self.play_btn.clicked.connect(self._toggle)
            row.addWidget(self.play_btn)
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, int(note["duration"] * 1000))
            self.slider.sliderReleased.connect(lambda: self.play_from(self.slider.value() / 1000, preroll=0.0))
            row.addWidget(self.slider, 1)
            self.where = label(f"0:00 / {clock(note['duration'])}", "helpText")
            row.addWidget(self.where)
            bar.box.addLayout(row)
            card.box.addWidget(bar)
        inner = QVBoxLayout()
        inner.setContentsMargins(0, 10, 0, 0)
        inner.setSpacing(2)
        inner.addWidget(label("Transcript", size=14, bold=True))
        order = [s for s in sorted(names) if s != OVERLAPPING_LABEL]
        self._speaker_inputs = {}
        if order:
            rename_box = Card("surfaceRaised", spacing=6)
            rename_box.box.addWidget(eyebrow("Speakers (correct once to update all segments & notes)"))
            for i, s in enumerate(order):
                s_row = QHBoxLayout()
                s_row.setSpacing(8)
                s_row.addWidget(dot(SPEAKER_COLORS[i % len(SPEAKER_COLORS)], 9))
                edit = QLineEdit(names.get(s, ""))
                edit.setPlaceholderText(speaker_name(s, {}))
                edit.setMinimumWidth(140)

                def _save_inline(spk=s, box=edit):
                    new_val = box.text().strip()
                    if new_val != (names.get(spk) or ""):
                        self._apply_speaker_rename(spk, new_val)

                edit.editingFinished.connect(_save_inline)
                self._speaker_inputs[s] = edit
                s_row.addWidget(edit, 1)
                rename_box.box.addLayout(s_row)
            inner.addWidget(rename_box)
        if self._pending_save_voice and has_audio:
            spk_key, spk_new_name = self._pending_save_voice
            save_card = Card("surfaceRaised", spacing=6)
            save_row = QHBoxLayout()
            save_row.addWidget(label(f"Save {spk_new_name}'s voiceprint for future meetings?", bold=True, wrap=True), 1)
            save_row.addWidget(button("Save voice", "primaryBtn", on_click=lambda _=False, k=spk_key, n=spk_new_name: self._save_voice_for_next_time(k, n)))
            save_row.addWidget(button("Dismiss", on_click=self._dismiss_save_voice))
            save_card.box.addLayout(save_row)
            inner.addWidget(save_card)
        for turn in turns(note["transcript"] or []):
            is_overlap = turn["speaker"] == OVERLAPPING_LABEL
            color = "#F59E0B" if is_overlap else (SPEAKER_COLORS[order.index(turn["speaker"]) % len(SPEAKER_COLORS)] if turn["speaker"] in order else "#5F6368")
            head = QHBoxLayout()
            head.setSpacing(6)
            if is_overlap:
                who = label(OVERLAPPING_LABEL, bold=True, color=color)
            else:
                who = QPushButton(speaker_name(turn["speaker"], names))
                who.setObjectName("linkBtn")
                who.setCursor(Qt.CursorShape.PointingHandCursor)
                who.setStyleSheet(f"color: {color}; font-weight: 700; padding: 0;")
                who.clicked.connect(lambda _=False, s=turn["speaker"]: self._name(s))
            head.addWidget(who)
            at = clock(turn["start"])
            if has_audio:
                head.addWidget(time_button(at, lambda _=False, t=turn["start"]: self.play_from(t, preroll=1.0)))
            else:
                head.addWidget(label(at, "helpText"))
            head.addStretch()
            inner.addSpacing(8)
            inner.addLayout(head)
            inner.addWidget(label(turn["text"], wrap=True, select=True))
        card.box.addLayout(inner)
        card.setMinimumWidth(320)
        return card

    def _apply_speaker_rename(self, speaker: str, new_name: str) -> None:
        note = self.store.get(self.note_id)
        if not note:
            return
        cleaned = new_name.strip()
        names = dict(note["speakers"] or {})
        names[speaker] = cleaned
        self.store.rename_speakers(self.note_id, names)
        if cleaned and cleaned not in ("Unknown speaker", OVERLAPPING_LABEL) and note.get("audio") and Path(note["audio"]).exists():
            self._pending_save_voice = (speaker, cleaned)
        else:
            self._pending_save_voice = None
        QTimer.singleShot(0, self.refresh)
        self.changed.emit()

    def _on_voice_saved(self) -> None:
        self.refresh()
        self.changed.emit()

    def _save_voice_for_next_time(self, speaker_key: str, name: str) -> None:
        note = self.store.get(self.note_id)
        self._pending_save_voice = None
        self.refresh()
        if note and note.get("audio"):
            audio_path = Path(note["audio"])
            transcript = list(note.get("transcript") or [])

            def _worker():
                try:
                    emb = extract_speaker_embedding_from_note(audio_path, transcript, speaker_key)
                    if emb is not None:
                        save_team_voiceprint(name, emb, source="corrected")
                finally:
                    self._bridge.voice_saved.emit()

            threading.Thread(target=_worker, daemon=True).start()

    def _dismiss_save_voice(self) -> None:
        self._pending_save_voice = None
        self.refresh()

    def _name(self, speaker: str) -> None:
        if speaker == OVERLAPPING_LABEL:
            return
        note = self.store.get(self.note_id)
        if not note:
            return
        names = dict(note["speakers"] or {})
        name, ok = QInputDialog.getText(self, "Name this speaker", f"Who is {speaker_name(speaker, names)}?", text=names.get(speaker, ""))
        if ok:
            self._apply_speaker_rename(speaker, name)

    def _markdown(self) -> str:
        note = self.store.get(self.note_id)
        if not note:
            return ""
        names = note["speakers"] or {}
        notes = note["notes"] or {"summary": "", "key_points": [], "decisions": [], "action_items": []}
        named = {"main_point": with_names(notes.get("main_point", ""), names),
                 "summary": with_names(notes.get("summary", ""), names),
                 "topics": [{**t, "title": with_names(t["title"], names)} for t in notes.get("topics", [])],
                 "action_items": [{**a, "who": with_names(a.get("who", ""), names), "what": with_names(a["what"], names)}
                                  for a in notes.get("action_items", [])],
                 "numbers": [{**n, "speaker": speaker_name(n["speaker"], names)} for n in notes.get("numbers", [])]}
        for key in ("key_points", "decisions", "open_questions", "next_steps"):
            named[key] = [{**k, "text": with_names(k["text"], names)} for k in notes.get(key, [])]
        return to_markdown(named, note["title"])

    def _copy(self) -> None:
        md = self._markdown()
        if md:
            QGuiApplication.clipboard().setText(md)

    def _export(self) -> None:
        note = self.store.get(self.note_id)
        if not note:
            return
        safe_title = re.sub(r'[/\\:*?"<>|]', '_', note.get("title") or "Meeting")
        default = str(Path.home() / "Documents" / f"{safe_title}.md")
        path, _ = QFileDialog.getSaveFileName(self, "Export notes", default, "Markdown (*.md)")
        if path:
            Path(path).write_text(self._markdown(), encoding="utf-8")

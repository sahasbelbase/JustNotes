"""The main window: Just Talk's sidebar on the left, one screen at a time on the right."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QStackedWidget, QVBoxLayout, QWidget)

from .. import pipeline
from ..mcp_server import LocalMCPServer
from ..paths import model_home
from . import icons
from .library import LibraryPage
from .note_view import NotePage
from .recording import RecordingPage
from .settings_view import VERSION, SettingsPage
from .theme import ThemeManager
from .widgets import deadline, Card, Segmented, button, clear, dot, label, logo_pixmap, with_names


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
            return "Kriti, the Nepali speech engine, isn't on this computer."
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
    run_ui = Signal(object)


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
            names = items[0].get("speakers") if items[0].get("speakers") is not None else ((self.store.get(note_id) or {}).get("speakers") or {})
            for t in items:
                row = QHBoxLayout()
                tick = QCheckBox()
                tick.toggled.connect(lambda on, t=t: (self.store.set_task_done(t["note_id"], t["idx"], on), QTimer.singleShot(300, self.refresh)))
                row.addWidget(tick, 0, Qt.AlignmentFlag.AlignTop)
                who = with_names(t.get("who") or "", names) or "Not assigned"
                text = QVBoxLayout()
                text.setSpacing(0)
                text.addWidget(label(f"<b>{who}</b> {with_names(t['what'], names)}", wrap=True))
                text.addWidget(label(deadline(t.get("when")), "helpText"))
                row.addLayout(text, 1)
                card.box.addLayout(row)
            self.box.addWidget(card)
        self.box.addStretch()


class VoicePage(QWidget):
    """My voice: enrollment, profile status, reference take playback, and Text to Speech playground."""

    def __init__(self, recognizer_getter=None, settings=None):
        super().__init__()
        self.recognizer_getter = recognizer_getter
        if settings is None:
            from ..settings import Settings
            self.settings = Settings.load()
        else:
            self.settings = settings
        self._playing_pid = None
        self._playing_btn = None
        self._is_speaking_tts = False
        self._last_generated_audio = None
        self._progress_timer = None
        self._is_polling_url = False
        self._ui_bridge = _Bridge(self)
        self._ui_bridge.run_ui.connect(lambda fn: fn(), Qt.ConnectionType.QueuedConnection)

        from ..audio.tts import SpeechSynthesizer
        self.tts = SpeechSynthesizer()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self.scroll)

        self.body = QWidget()
        self.scroll.setWidget(self.body)
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(36, 28, 36, 36)
        self.box.setSpacing(16)

    def _on_ui(self, fn) -> None:
        self._ui_bridge.run_ui.emit(fn)

    def _stop_playback(self) -> None:
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        if self._playing_btn:
            try:
                self._playing_btn.setText("Listen")
                self._playing_btn.setIcon(icons.icon("volume", size=14))
            except Exception:
                pass
        self._playing_pid = None
        self._playing_btn = None

    def _stop_tts(self) -> None:
        if hasattr(self, "_progress_timer") and self._progress_timer:
            self._progress_timer.stop()
        if hasattr(self, "tts_progress_bar"):
            self.tts_progress_bar.setVisible(False)
        if hasattr(self, "tts") and self.tts:
            self.tts.stop()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        self._is_speaking_tts = False
        if hasattr(self, "tts_status"):
            self.tts_status.setText("Stopped")
        if hasattr(self, "tts_play_btn"):
            self.tts_play_btn.setText("Speak text")
            self.tts_play_btn.setIcon(icons.icon("play", size=14))
            self.tts_play_btn.setEnabled(True)

    def hideEvent(self, event) -> None:
        self._stop_playback()
        self._stop_tts()
        super().hideEvent(event)

    def refresh(self) -> None:
        self._stop_playback()
        self._stop_tts()
        clear(self.box)
        from ..audio.voice_profile import ENROLLMENT_PHRASES, VoiceProfile, read_take_wav
        from ..audio.voice_cloner import APPROX_SIZE_GB, is_cloner_available, is_omnivoice_downloaded

        self.box.addWidget(label("My voice", size=20, bold=True))
        self.box.addWidget(
            label("A voice profile made and kept on this computer. Teaches Just Notes to recognize when you speak "
                  "in meetings, tag action items automatically, and synthesize natural speech.", "helpText", wrap=True)
        )

        profile = VoiceProfile.load()
        if profile:
            # Enrolled Profile Card
            card = Card()
            header = QHBoxLayout()
            header.addWidget(dot("#10B981", 9))
            header.addWidget(label("Voice profile active", size=15, bold=True))
            header.addStretch()
            if profile.updated:
                header.addWidget(label(f"Updated {profile.updated[:10]}", "helpText"))
            card.box.addLayout(header)

            stats_row = QHBoxLayout()
            stats_row.setSpacing(20)

            name_col = QVBoxLayout()
            name_col.addWidget(label("Name", "helpText"))
            name_col.addWidget(label(profile.name or "Me", bold=True))
            stats_row.addLayout(name_col)

            cons_col = QVBoxLayout()
            cons_col.addWidget(label("Consistency", "helpText"))
            qual = "High consistency" if profile.consistency >= 0.70 else "Acceptable"
            cons_col.addWidget(label(f"{profile.consistency:.2f} · {qual}", bold=True))
            stats_row.addLayout(cons_col)

            thresh_col = QVBoxLayout()
            thresh_col.addWidget(label("Match threshold", "helpText"))
            thresh_col.addWidget(label(f"{profile.threshold:.2f}", bold=True))
            stats_row.addLayout(thresh_col)

            stats_row.addStretch()
            card.box.addLayout(stats_row)

            # Action buttons
            btn_row = QHBoxLayout()
            btn_row.setSpacing(12)
            reenroll_btn = button("Re-enroll voice (~30s)", "primaryBtn", icon="mic", on_click=self._open_enrollment)
            btn_row.addWidget(reenroll_btn)

            del_btn = QPushButton("Delete profile")
            del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            del_btn.setStyleSheet("color: #DC2626; border: 1px solid rgba(220,38,38,0.3); border-radius: 6px; padding: 5px 12px;")
            del_btn.clicked.connect(self._delete_profile)
            btn_row.addWidget(del_btn)
            btn_row.addStretch()
            card.box.addLayout(btn_row)
            self.box.addWidget(card)

            # Reference Takes Card
            takes_card = Card()
            takes_card.box.addWidget(label("Enrolled reference takes", size=14, bold=True))
            takes_card.box.addWidget(label("Three short phrases recorded to extract your CAM++ speaker embedding.", "helpText"))

            for phrase in ENROLLMENT_PHRASES:
                pid = phrase["id"]
                p_path = profile.clip_path(pid)
                p_row = QHBoxLayout()
                p_row.setSpacing(12)
                p_col = QVBoxLayout()
                p_col.setSpacing(2)
                p_col.addWidget(label(phrase["title"], bold=True))
                p_col.addWidget(label(f"“{phrase['text']}”", "helpText", wrap=True))
                p_row.addLayout(p_col, 1)

                if p_path and p_path.exists():
                    p_btn = QPushButton("Listen")
                    p_btn.setObjectName("chipBtn")
                    p_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    p_btn.setIcon(icons.icon("volume", size=14))
                    p_btn.clicked.connect(lambda _=False, path=p_path, b=p_btn, i=pid: self._toggle_clip(path, b, i))
                    p_row.addWidget(p_btn, 0, Qt.AlignmentFlag.AlignVCenter)
                takes_card.box.addLayout(p_row)
            self.box.addWidget(takes_card)
        else:
            # Not Enrolled Card
            card = Card()
            header = QHBoxLayout()
            header.addWidget(dot("#F59E0B", 9))
            header.addWidget(label("Not enrolled yet", size=15, bold=True))
            header.addStretch()
            card.box.addLayout(header)

            card.box.addWidget(
                label("Enroll your voice in ~30 seconds across 3 short phrases (English, Nepali, mixed speech). "
                      "Just Notes will recognize your voice in meetings, label your turns with your name, "
                      "and clean click artifacts automatically.", "lead", wrap=True)
            )

            enroll_btn = button("Enroll my voice (~30s)", "primaryBtn", icon="mic", on_click=self._open_enrollment)
            card.box.addWidget(enroll_btn, 0, Qt.AlignmentFlag.AlignLeft)
            self.box.addWidget(card)

        # ── Text to Speech Playground ─────────────────────────────────────
        tts_card = Card()
        tts_header = QHBoxLayout()
        tts_header.addWidget(label("Text to Speech", size=15, bold=True))
        tts_header.addStretch()
        self.tts_status = label("Ready", "helpText")
        tts_header.addWidget(self.tts_status)
        tts_card.box.addLayout(tts_header)

        tts_card.box.addWidget(
            label("Type or paste any text in Nepali, English, or mixed speech to hear it spoken on this computer.", "helpText", wrap=True)
        )

        self.tts_input = QPlainTextEdit()
        self.tts_input.setPlaceholderText("Type something to speak, e.g. 'नमस्ते, भोलि मिटिङ छ' or 'The meeting summary is ready for review.'")
        self.tts_input.setFixedHeight(72)
        self.tts_input.setStyleSheet("font-size: 13px; line-height: 1.4;")
        tts_card.box.addWidget(self.tts_input)

        # Quick phrase chips
        chips_row = QHBoxLayout()
        chips_row.setSpacing(8)
        chips_row.addWidget(label("Try phrase:", "helpText"))
        for text_val, title in [
            ("नमस्ते, भोलि मिटिङ छ।", "🇳🇵 नेपाली"),
            ("The project presentation is ready for review.", "🇬🇧 English"),
            ("Tomorrow's meeting is at 10, सुरु गरौँ।", "🌐 Mixed"),
        ]:
            b = QPushButton(title)
            b.setObjectName("chipBtn")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, t=text_val: self.tts_input.setPlainText(t))
            chips_row.addWidget(b)
        chips_row.addStretch()
        tts_card.box.addLayout(chips_row)

        # Engine selection row
        engine_row = QHBoxLayout()
        engine_row.setSpacing(12)
        engine_row.addWidget(label("Voice engine:", bold=True))

        cur_engine = getattr(self.settings, "voice_engine", "system") or "system"
        if cur_engine not in ("system", "cloned"):
            cur_engine = "system"
        self.engine_selector = Segmented(
            [("system", "Apple Speech (Instant · 0 MB)"), ("cloned", "My Cloned Voice (Kaggle GPU)")],
            cur_engine,
        )
        engine_row.addWidget(self.engine_selector)
        engine_row.addStretch()
        tts_card.box.addLayout(engine_row)

        # Kaggle GPU Voice Server Card
        self.cloner_info = Card("surfaceRaised")
        cloner_box = QVBoxLayout()
        cloner_box.setSpacing(8)

        head_row = QHBoxLayout()
        self.server_status_dot = dot("#9CA3AF", 8)
        head_row.addWidget(self.server_status_dot)
        head_row.addWidget(label("Kaggle GPU Voice Server", bold=True))
        head_row.addStretch()

        self.server_state_lbl = label("Checking…", "helpText")
        head_row.addWidget(self.server_state_lbl)
        cloner_box.addLayout(head_row)

        cloner_box.addWidget(
            label("Runs OmniVoice zero-shot voice cloning on a free Kaggle GPU. Just Notes manages launching, "
                  "connecting, and API requests automatically with 0 MB disk space used on this computer.",
                  "helpText", wrap=True)
        )

        # Control buttons row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.start_server_btn = button("Launch Kaggle Server", "primaryBtn", icon="play", on_click=self._launch_kaggle_server)
        btn_row.addWidget(self.start_server_btn)

        self.check_status_btn = QPushButton("Check status")
        self.check_status_btn.setObjectName("chipBtn")
        self.check_status_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.check_status_btn.setIcon(icons.icon("refresh", size=14))
        self.check_status_btn.clicked.connect(self._check_kaggle_status)
        btn_row.addWidget(self.check_status_btn)

        help_btn = QPushButton("Details")
        help_btn.setObjectName("chipBtn")
        help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        help_btn.setIcon(icons.icon("external", size=14))
        help_btn.clicked.connect(self._show_kaggle_guide)
        btn_row.addWidget(help_btn)

        btn_row.addStretch()
        cloner_box.addLayout(btn_row)

        # Endpoint row
        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        url_row.addWidget(label("Endpoint:", bold=True))
        self.server_url_input = QLineEdit()
        self.server_url_input.setPlaceholderText("Auto-detected when server launches…")
        saved_url = getattr(self.settings, "voice_cloner_url", "")
        self.server_url_input.setText(saved_url)
        self.server_url_input.textChanged.connect(self._save_server_url)
        url_row.addWidget(self.server_url_input, 1)

        self.test_conn_btn = QPushButton("Test")
        self.test_conn_btn.setObjectName("chipBtn")
        self.test_conn_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.test_conn_btn.clicked.connect(self._test_server_connection)
        url_row.addWidget(self.test_conn_btn)
        cloner_box.addLayout(url_row)

        self.server_conn_lbl = label("Click 'Launch Kaggle Server' to start GPU synthesis.", "helpText")
        cloner_box.addWidget(self.server_conn_lbl)

        self.cloner_info.box.addLayout(cloner_box)
        tts_card.box.addWidget(self.cloner_info)
        self.cloner_info.setVisible(self.engine_selector.current == "cloned")

        def _on_engine_change(key: str):
            self.cloner_info.setVisible(key == "cloned")
            self.settings.voice_engine = key
            self.settings.save()
            if key == "cloned":
                self._check_kaggle_status()
        self.engine_selector.changed.connect(_on_engine_change)

        # Progress bar & live metrics
        self.tts_progress_bar = QProgressBar()
        self.tts_progress_bar.setFixedHeight(5)
        self.tts_progress_bar.setTextVisible(False)
        self.tts_progress_bar.setStyleSheet(
            "QProgressBar { border: none; background: rgba(142,142,147,0.18); border-radius: 2px; } "
            "QProgressBar::chunk { background: #6C8EEF; border-radius: 2px; }"
        )
        self.tts_progress_bar.setVisible(False)
        tts_card.box.addWidget(self.tts_progress_bar)

        self.tts_metrics_lbl = label("", "helpText", wrap=True)
        tts_card.box.addWidget(self.tts_metrics_lbl)

        # Action buttons row
        act_row = QHBoxLayout()
        act_row.setSpacing(10)
        self.tts_play_btn = button("Speak text", "primaryBtn", icon="play", on_click=self._speak_text)
        act_row.addWidget(self.tts_play_btn)

        self.tts_stop_btn = QPushButton("Stop")
        self.tts_stop_btn.setObjectName("chipBtn")
        self.tts_stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tts_stop_btn.setIcon(icons.icon("stop", size=14))
        self.tts_stop_btn.clicked.connect(self._stop_tts)
        act_row.addWidget(self.tts_stop_btn)

        act_row.addWidget(label("Speed:", "helpText"))
        self.speed_selector = Segmented([("0.85", "0.85x"), ("1.0", "1.0x"), ("1.15", "1.15x"), ("1.3", "1.3x")], "1.0")
        act_row.addWidget(self.speed_selector)

        self.export_wav_btn = QPushButton("Export WAV")
        self.export_wav_btn.setObjectName("chipBtn")
        self.export_wav_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_wav_btn.setIcon(icons.icon("download", size=14))
        self.export_wav_btn.setEnabled(self._last_generated_audio is not None)
        self.export_wav_btn.clicked.connect(self._export_audio_wav)
        act_row.addWidget(self.export_wav_btn)

        act_row.addStretch()
        tts_card.box.addLayout(act_row)

        self.box.addWidget(tts_card)

        # What this does / privacy card
        info = Card("surfaceRaised")
        info.box.addWidget(label("How Just Notes uses your voice", size=14, bold=True))
        info.box.addWidget(label("● <b>Automatic speaker diarization:</b> In multi-speaker meetings, your speech is automatically matched to your profile and tagged as 'Me'.", wrap=True))
        info.box.addWidget(label("● <b>100% private on this computer:</b> CAM++ 512-dimensional voice embeddings are computed locally. No biometric voice data is ever transmitted anywhere.", wrap=True))
        info.box.addWidget(label("● <b>Shared with Just Talk:</b> Profile is stored in application support and works seamlessly across both Just Notes and Just Talk.", wrap=True))
        self.box.addWidget(info)

        self.box.addStretch()

        if self.engine_selector.current == "cloned":
            QTimer.singleShot(100, self._check_kaggle_status)

    def _save_server_url(self, text: str) -> None:
        self.settings.voice_cloner_url = text.strip()
        self.settings.save()

    def _check_kaggle_status(self) -> None:
        from ..audio.kaggle_controller import check_server_status
        from ..audio.voice_cloner import test_remote_server

        url = self.server_url_input.text().strip() if hasattr(self, "server_url_input") else ""

        def _worker():
            if url:
                ok, msg = test_remote_server(url, timeout=3.0)
                if ok:
                    def _live():
                        self.server_status_dot.setStyleSheet("background: #10B981; border-radius: 4px;")
                        self.server_state_lbl.setText("Running")
                        self.server_conn_lbl.setText(f"Connected: {msg}")
                        self.start_server_btn.setText("Restart Server")
                    self._on_ui(_live)
                    return

            st, desc = check_server_status()
            def _done():
                if st == "running":
                    self.server_status_dot.setStyleSheet("background: #F59E0B; border-radius: 4px;")
                    self.server_state_lbl.setText("Booting on Kaggle…")
                    self.server_conn_lbl.setText("GPU container running. Waiting for tunnel endpoint…")
                    self.start_server_btn.setText("Restart Server")
                    self._start_url_polling()
                elif st == "queued":
                    self.server_status_dot.setStyleSheet("background: #F59E0B; border-radius: 4px;")
                    self.server_state_lbl.setText("Queued on Kaggle")
                    self.server_conn_lbl.setText("Waiting for Kaggle to provision GPU container…")
                    self.start_server_btn.setText("Restart Server")
                    self._start_url_polling()
                else:
                    self.server_status_dot.setStyleSheet("background: #9CA3AF; border-radius: 4px;")
                    self.server_state_lbl.setText("Stopped")
                    self.server_conn_lbl.setText("Click 'Launch Kaggle Server' to start.")
                    self.start_server_btn.setText("Launch Kaggle Server")
            self._on_ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _launch_kaggle_server(self) -> None:
        from ..audio.kaggle_controller import push_and_start_server

        self.start_server_btn.setEnabled(False)
        self.start_server_btn.setText("Launching…")
        self.server_status_dot.setStyleSheet("background: #F59E0B; border-radius: 4px;")
        self.server_state_lbl.setText("Pushing to Kaggle…")
        self.server_conn_lbl.setText("Deploying server.py to Kaggle GPU worker…")

        def _worker():
            ok, msg = push_and_start_server()
            def _done():
                self.start_server_btn.setEnabled(True)
                if ok:
                    self.server_state_lbl.setText("Booting on Kaggle…")
                    self.server_conn_lbl.setText("Kernel pushed! Waiting for GPU boot & tunnel…")
                    self.start_server_btn.setText("Restart Server")
                    self._start_url_polling()
                else:
                    self.server_status_dot.setStyleSheet("background: #EF4444; border-radius: 4px;")
                    self.server_state_lbl.setText("Launch Failed")
                    self.server_conn_lbl.setText(f"Error: {msg}")
                    self.start_server_btn.setText("Retry Launch")
            self._on_ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_url_polling(self) -> None:
        if getattr(self, "_is_polling_url", False):
            return
        self._is_polling_url = True

        from ..audio.kaggle_controller import poll_channel_for_url

        def _worker():
            def _progress(status_text):
                self._on_ui(lambda s=status_text: self.server_conn_lbl.setText(s))

            url = poll_channel_for_url(timeout_s=180.0, status_cb=_progress)
            self._is_polling_url = False

            def _done():
                if url:
                    self.server_url_input.setText(url)
                    self.server_status_dot.setStyleSheet("background: #10B981; border-radius: 4px;")
                    self.server_state_lbl.setText("Running")
                    self.server_conn_lbl.setText(f"Connected to GPU: {url}")
                    self.start_server_btn.setText("Restart Server")
                    self.tts_status.setText("Kaggle GPU server ready!")
                else:
                    self.server_conn_lbl.setText("Waiting timed out. Click 'Check status' or 'Restart Server'.")
            self._on_ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _test_server_connection(self) -> None:
        url = self.server_url_input.text().strip() if hasattr(self, "server_url_input") else ""
        if not url:
            self.server_conn_lbl.setText("Please enter a URL or launch the server first.")
            self.server_status_dot.setStyleSheet("background: #EF4444; border-radius: 4px;")
            return

        self.test_conn_btn.setEnabled(False)
        self.test_conn_btn.setText("…")
        self.server_conn_lbl.setText("Testing connection…")
        self.server_status_dot.setStyleSheet("background: #F59E0B; border-radius: 4px;")

        from ..audio.voice_cloner import test_remote_server

        def _worker():
            ok, msg = test_remote_server(url)

            def _done():
                self.test_conn_btn.setEnabled(True)
                self.test_conn_btn.setText("Test")
                if ok:
                    self.server_conn_lbl.setText(f"Connected: {msg}")
                    self.server_status_dot.setStyleSheet("background: #10B981; border-radius: 4px;")
                else:
                    self.server_conn_lbl.setText(f"Failed: {msg}")
                    self.server_status_dot.setStyleSheet("background: #EF4444; border-radius: 4px;")

            self._on_ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _show_kaggle_guide(self) -> None:
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QDialog

        dlg = QDialog(self)
        dlg.setWindowTitle("Kaggle GPU Voice Server Details")
        dlg.setMinimumWidth(540)
        box = QVBoxLayout(dlg)
        box.setContentsMargins(24, 20, 24, 24)
        box.setSpacing(14)

        box.addWidget(label("Automated Kaggle GPU Voice Server", size=16, bold=True))
        box.addWidget(
            label("Just Notes automatically manages the Kaggle GPU kernel through the Kaggle API. "
                  "When you click 'Launch Kaggle Server', it deploys OmniVoice, provisions a free GPU worker, "
                  "and establishes a secure Cloudflare tunnel to synthesize your voice.", "helpText", wrap=True)
        )

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        kaggle_url_btn = button("Open Kaggle.com", "primaryBtn", icon="external", on_click=lambda: QDesktopServices.openUrl(QUrl("https://www.kaggle.com/code/sahasbelbase/justnotes-voice-server")))
        btn_row.addWidget(kaggle_url_btn)

        copy_code_btn = QPushButton("Copy Server Script")
        copy_code_btn.setObjectName("chipBtn")
        def _copy():
            server_py = Path(__file__).resolve().parent.parent.parent / "kaggle" / "server.py"
            if server_py.exists():
                text = server_py.read_text(encoding="utf-8")
                QGuiApplication.clipboard().setText(text)
                copy_code_btn.setText("Copied!")
                QTimer.singleShot(2000, lambda: copy_code_btn.setText("Copy Server Script"))
        copy_code_btn.clicked.connect(_copy)
        btn_row.addWidget(copy_code_btn)

        btn_row.addStretch()
        box.addLayout(btn_row)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        box.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignRight)

        dlg.exec()

    def _export_audio_wav(self) -> None:
        if self._last_generated_audio is None or len(self._last_generated_audio) == 0:
            QMessageBox.information(self, "No Audio", "Please synthesize speech first before exporting.")
            return

        from ..audio.voice_profile import write_take_wav

        default_path = str(Path.home() / "Desktop" / "my_cloned_voice.wav")
        path, _ = QFileDialog.getSaveFileName(self, "Export Synthesized Audio", default_path, "WAV audio files (*.wav)")
        if path:
            write_take_wav(Path(path), self._last_generated_audio, sr=24000)
            self.tts_status.setText(f"Exported {Path(path).name}")
            self.tts_metrics_lbl.setText(f"💾 Saved WAV file to: {path}")

    def _speak_text(self) -> None:
        text = self.tts_input.toPlainText().strip() if hasattr(self, "tts_input") else ""
        if not text:
            self.tts_status.setText("Please enter text first.")
            return

        self._stop_playback()
        self._stop_tts()

        from ..audio.tts import detect_language
        lang = detect_language(text)

        engine_mode = self.engine_selector.current if hasattr(self, "engine_selector") else "system"

        if engine_mode == "cloned":
            from ..audio.voice_profile import VoiceProfile
            profile = VoiceProfile.load()
            if not profile or not profile.clips:
                self.tts_status.setText("Please enroll your voice above first.")
                QMessageBox.information(
                    self,
                    "Voice Not Enrolled",
                    "Please enroll your voice first using the 3 short reference phrases above. "
                    "Just Notes needs your voice sample to clone your voice.",
                )
                return

            server_url = self.server_url_input.text().strip() if hasattr(self, "server_url_input") else ""
            if not server_url:
                reply = QMessageBox.question(
                    self,
                    "Launch Kaggle GPU Server?",
                    "The Kaggle GPU Voice Server is not online yet.\n\n"
                    "Would you like Just Notes to launch it on Kaggle now?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self._launch_kaggle_server()
                else:
                    self._speak_apple(text, lang)
                return

            import time
            from ..audio.voice_cloner import estimate_processing_time, generate_remote, split_text_into_sentences

            speed = float(self.speed_selector.current) if hasattr(self, "speed_selector") else 1.0
            sentences = split_text_into_sentences(text)

            if len(sentences) > 1:
                # Multi-sentence streaming pipeline: play first sentence immediately while generating the next
                self.tts_status.setText(f"Streaming (1/{len(sentences)})…")
                self.tts_play_btn.setEnabled(False)
                self.tts_play_btn.setText("Speaking…")
                self.tts_play_btn.setIcon(icons.icon("soundwave", size=14))
                self._is_speaking_tts = True
                self.tts_progress_bar.setValue(10)
                self.tts_progress_bar.setVisible(True)
                self.tts_metrics_lbl.setText(f"🎙️ Generating first sentence… (1/{len(sentences)})")

                def _stream_worker():
                    import queue
                    import numpy as np
                    import sounddevice as sd
                    sr = 24000
                    q = queue.Queue(maxsize=2)
                    collected = []
                    total_bytes = 0
                    t_start = time.time()

                    def _producer():
                        for idx, s in enumerate(sentences):
                            if not self._is_speaking_tts:
                                break
                            res = generate_remote(
                                server_url,
                                s,
                                lang=lang,
                                profile=profile,
                                num_step=16,
                                speed=speed,
                            )
                            q.put((idx, s, res))
                        q.put(None)

                    threading.Thread(target=_producer, daemon=True).start()

                    while self._is_speaking_tts:
                        try:
                            item = q.get(timeout=60)
                        except queue.Empty:
                            break
                        if item is None or not self._is_speaking_tts:
                            break
                        idx, s, res = item
                        audio = res[0]
                        stats = getattr(res, "stats", {})
                        if audio is not None and len(audio) > 0:
                            collected.append(audio)
                            total_bytes += stats.get("bytes_downloaded", 0)

                            pct = int(((idx + 1) / len(sentences)) * 100)
                            def _on_play(i=idx, text_chunk=s, p=pct):
                                self.tts_status.setText(f"Speaking ({i + 1}/{len(sentences)})…")
                                self.tts_metrics_lbl.setText(f"🎙️ Speaking ({i + 1}/{len(sentences)}): \"{text_chunk[:40]}…\"")
                                self.tts_progress_bar.setValue(p)
                            self._on_ui(_on_play)

                            sd.play(audio, samplerate=sr)
                            sd.wait()

                    if collected:
                        self._last_generated_audio = collected[0] if len(collected) == 1 else np.concatenate(collected)

                    def _stream_finish():
                        self._is_speaking_tts = False
                        self.tts_play_btn.setEnabled(True)
                        self.tts_play_btn.setText("Speak text")
                        self.tts_play_btn.setIcon(icons.icon("play", size=14))
                        self.tts_status.setText("Finished")
                        QTimer.singleShot(2500, lambda: self.tts_progress_bar.setVisible(False))
                        if collected:
                            self.export_wav_btn.setEnabled(True)
                            tot_dur = sum(len(a) for a in collected) / 24000.0
                            tot_time = round(time.time() - t_start, 2)
                            self.tts_metrics_lbl.setText(
                                f"✅ Streamed {len(collected)} sentences ({tot_dur:.1f}s audio in {tot_time}s · {total_bytes/1024.0:.1f} KB)"
                            )
                    self._on_ui(_stream_finish)

                threading.Thread(target=_stream_worker, daemon=True).start()
                return

            # Single-sentence generation
            est_time = estimate_processing_time(text)
            start_time = time.time()

            self.tts_status.setText("Processing on Kaggle GPU…")
            self.tts_play_btn.setEnabled(False)
            self.tts_play_btn.setText("Generating…")
            self.tts_play_btn.setIcon(icons.icon("soundwave", size=14))
            self._is_speaking_tts = True

            self.tts_progress_bar.setValue(6)
            self.tts_progress_bar.setVisible(True)
            self.tts_metrics_lbl.setText(f"⏱️ Synthesizing on GPU… Est. time ~{est_time:.1f}s")

            # Real-time countdown and elapsed timer
            if hasattr(self, "_progress_timer") and self._progress_timer:
                self._progress_timer.stop()
            self._progress_timer = QTimer(self)

            def _tick():
                if not self._is_speaking_tts:
                    self._progress_timer.stop()
                    return
                elapsed = time.time() - start_time
                rem = max(0.1, est_time - elapsed)
                pct = min(92, int((elapsed / est_time) * 100))
                self.tts_progress_bar.setValue(pct)
                self.tts_metrics_lbl.setText(
                    f"⏱️ Synthesizing on GPU… ~{rem:.1f}s remaining ({elapsed:.1f}s elapsed · Est. {est_time:.1f}s)"
                )

            self._progress_timer.timeout.connect(_tick)
            self._progress_timer.start(100)

            def _on_download(bytes_read, total_size):
                kb = bytes_read / 1024.0
                def _update_dl(k=kb):
                    self.tts_progress_bar.setValue(96)
                    self.tts_metrics_lbl.setText(f"📥 Downloading audio… {k:.1f} KB received")
                self._on_ui(_update_dl)

            def _remote_worker():
                res = generate_remote(
                    server_url,
                    text,
                    lang=lang,
                    profile=profile,
                    progress_cb=_on_download,
                    num_step=16,
                    speed=speed,
                )
                audio, err = res[0], res[1]
                stats = getattr(res, "stats", {})

                def _handle_result():
                    if hasattr(self, "_progress_timer") and self._progress_timer:
                        self._progress_timer.stop()

                    self.tts_play_btn.setEnabled(True)
                    self.tts_play_btn.setText("Speak text")
                    self.tts_play_btn.setIcon(icons.icon("play", size=14))

                    if audio is not None and len(audio) > 0:
                        self._last_generated_audio = audio
                        self.export_wav_btn.setEnabled(True)
                        self.tts_progress_bar.setValue(100)
                        QTimer.singleShot(2500, lambda: self.tts_progress_bar.setVisible(False))

                        dur = stats.get("audio_duration_s", round(len(audio) / 24000.0, 1))
                        elapsed = stats.get("elapsed_s", 1.0)
                        kb = stats.get("bytes_downloaded", 0) / 1024.0
                        ratio = stats.get("speed_ratio", 1.0)
                        is_cached = stats.get("cached", False)

                        if is_cached:
                            self.tts_status.setText("Played from cache")
                            self.tts_metrics_lbl.setText(f"⚡ Instant playback from local cache ({dur}s audio · 0 KB transferred)")
                        else:
                            self.tts_status.setText("Finished")
                            self.tts_metrics_lbl.setText(
                                f"✅ Generated {dur}s audio in {elapsed}s ({ratio}x real-time speed) · {kb:.1f} KB downloaded"
                            )

                        try:
                            import sounddevice as sd
                            sd.play(audio, samplerate=24000)

                            def _wait_done():
                                sd.wait()
                                self._on_ui(lambda: self.tts_status.setText("Finished"))
                            threading.Thread(target=_wait_done, daemon=True).start()
                        except Exception as e:
                            self.tts_status.setText(f"Playback error: {e}")
                    else:
                        self._is_speaking_tts = False
                        self.tts_progress_bar.setVisible(False)
                        err_msg = err or "Unknown synthesis error"
                        self.tts_status.setText(f"Kaggle error: {err_msg[:40]}")
                        self.tts_metrics_lbl.setText(f"❌ Failed: {err_msg}")
                        reply = QMessageBox.question(
                            self,
                            "Kaggle Synthesis Failed",
                            f"Could not synthesize speech on Kaggle:\n{err_msg}\n\n"
                            "Would you like to speak using Apple Speech instead?",
                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        )
                        if reply == QMessageBox.StandardButton.Yes:
                            self._speak_apple(text, lang)

                self._on_ui(_handle_result)

            threading.Thread(target=_remote_worker, daemon=True).start()
            return

        # Default: Apple on-device speech
        self._speak_apple(text, lang)

    def _speak_apple(self, text: str, lang: str) -> None:
        self.tts_status.setText(f"Speaking ({lang})…")
        self.tts_play_btn.setText("Speaking…")
        self.tts_play_btn.setIcon(icons.icon("volume", size=14))
        self._is_speaking_tts = True

        def _on_done():
            self._is_speaking_tts = False
            self.tts_status.setText("Finished")
            self.tts_play_btn.setText("Speak text")
            self.tts_play_btn.setIcon(icons.icon("play", size=14))

        ok = self.tts.speak(text, lang=lang, rate=0.50, on_finish=_on_done)
        if not ok:
            _on_done()
            self.tts_status.setText("Couldn't start speech")

    def _open_enrollment(self) -> None:
        from .voice_enroll_dialog import VoiceEnrollDialog

        rec = self.recognizer_getter() if self.recognizer_getter else None
        dlg = VoiceEnrollDialog(recognizer=rec, parent=self)
        dlg.enrolled.connect(lambda _: self.refresh())
        dlg.exec()

    def _delete_profile(self) -> None:
        answer = QMessageBox.question(
            self,
            "Delete voice profile?",
            "Are you sure you want to delete your enrolled voice profile and audio clips? "
            "You can re-enroll at any time.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            from ..audio.voice_profile import VoiceProfile
            VoiceProfile.delete()
            self.refresh()

    def _toggle_clip(self, path: Path, btn: QPushButton, pid: str) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            return

        if self._playing_pid == pid:
            self._stop_playback()
            return

        self._stop_playback()

        from ..audio.voice_profile import read_take_wav
        audio = read_take_wav(path)
        if audio is None or len(audio) == 0:
            return

        self._playing_pid = pid
        self._playing_btn = btn
        btn.setText("Stop")
        btn.setIcon(icons.icon("stop", size=14))

        def _play_worker():
            try:
                sd.play(audio, samplerate=16000)
                sd.wait()
            finally:
                def _done():
                    if self._playing_pid == pid:
                        self._stop_playback()
                self._on_ui(_done)

        threading.Thread(target=_play_worker, daemon=True).start()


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
        self.voice = VoicePage(lambda: self.engines.recognizer, settings=settings)
        self.settings_page = SettingsPage(settings, self.engines)
        self.settings_page.appearance_changed.connect(self._appearance)
        self.settings_page.mcp_changed.connect(self._sync_mcp)
        self.mcp_server = LocalMCPServer(store_path=self.store.path, port=int(getattr(settings, "mcp_port", 8765) or 8765))
        if getattr(settings, "mcp_enabled", False):
            self._sync_mcp(True, self.mcp_server.port)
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
        if hasattr(self.store, "counts"):
            notes, tasks = self.store.counts()
        else:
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

    def _stopped(self, note_id: int, audio, live, source=None) -> None:
        self.open_note(note_id)
        self._set_status("Writing the transcript", "#3B82F6")

        def work():
            try:
                lines = live.finish_source(source) if source is not None else live.finish(audio)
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
            try:
                pipeline.rewrite_notes(self.store, note_id, self.settings, self.writer, progress=self.bridge.status.emit)
                note = self.store.get(note_id)
                if note and note.get("status") == "writing":
                    self.store.update(note_id, status="failed")
                    self.bridge.status.emit("Couldn't write notes")
            except Exception as e:
                print(f"[Notes] rewrite {note_id}: {e}", file=sys.stderr)
                self.store.update(note_id, status="failed")
                self.bridge.status.emit("Couldn't write notes")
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

    def _sync_mcp(self, enabled: bool, port: int) -> None:
        self.mcp_server.stop()
        if enabled:
            self.mcp_server.port = int(port)
            try:
                self.mcp_server.start()
            except OSError as e:
                print(f"[MCP] Couldn't start local MCP server on 127.0.0.1:{port}: {e}", file=sys.stderr)

    def closeEvent(self, event) -> None:
        if self.recording.is_recording():
            answer = QMessageBox.question(self, "Stop recording?", "A recording is still going. Stop it and keep it before closing?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.recording.stop()
        self.mcp_server.stop()
        self.note._stop_read_aloud()
        self.voice._stop_playback()
        super().closeEvent(event)

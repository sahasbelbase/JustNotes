"""Voice enrollment dialog: record 3 short phrases (~30 seconds) to build a voice profile.

The voice profile enables:
- Automatic speaker diarization (tagging "Me" during meetings)
- Clean, click-free audio takes (edge fades remove spacebar/mouse clicks)
- Future zero-shot read-aloud references (OmniVoice)
"""

from __future__ import annotations

import io
import sys
import threading
import time
import wave
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..audio.speaker_recognizer import SpeakerRecognizer
from ..audio.voice_profile import (
    ENROLLMENT_PHRASES,
    SAMPLE_RATE,
    VoiceProfile,
    build_voice_profile,
    clean_take_audio,
    save_team_voiceprint,
)
from ..recorder import MicRecorder
from . import icons
from .widgets import Card, button, dot, eyebrow, label


class VoiceEnrollDialog(QDialog):
    enrolled = Signal(object)  # emits VoiceProfile on success

    def __init__(self, recognizer: Optional[SpeakerRecognizer] = None, parent=None):
        super().__init__(parent)
        self.recognizer = recognizer or SpeakerRecognizer()
        self.mic: Optional[MicRecorder] = None
        self.step_idx = 0
        self.takes: Dict[str, np.ndarray] = {}  # pid -> raw audio
        self.is_recording = False
        self._start_time = 0.0

        self.setWindowTitle("Enroll your voice")
        self.setMinimumWidth(560)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        # Header
        header = QHBoxLayout()
        header.addWidget(label("Voice Enrollment", size=18, bold=True))
        header.addStretch()
        self.step_badge = label("Step 1 of 3", "helpText")
        header.addWidget(self.step_badge)
        layout.addLayout(header)

        layout.addWidget(
            label(
                "Read each short sentence clearly. Just Notes learns your voice so it knows "
                "when you are speaking in meetings and can read notes in your voice.",
                "helpText",
                wrap=True,
            )
        )

        # Name row
        name_box = QHBoxLayout()
        name_box.addWidget(label("Your name / label:", bold=True))
        self.name_input = QLineEdit("Me")
        self.name_input.setPlaceholderText("Me")
        self.name_input.setMaximumWidth(200)
        name_box.addWidget(self.name_input)
        name_box.addStretch()
        layout.addLayout(name_box)

        # Active phrase card
        self.card = Card()
        self.phrase_title = label("", size=14, bold=True)
        self.card.box.addWidget(self.phrase_title)

        self.phrase_text = label("", size=16, wrap=True)
        self.phrase_text.setStyleSheet(
            "padding: 16px; border-radius: 8px; background: rgba(127,127,127,0.08); font-size: 15px; line-height: 1.4;"
        )
        self.card.box.addWidget(self.phrase_text)

        # Audio level meter
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(6)
        self.meter.setStyleSheet(
            "QProgressBar { border: none; background: rgba(127,127,127,0.15); border-radius: 3px; } "
            "QProgressBar::chunk { background: #2563EB; border-radius: 3px; }"
        )
        self.card.box.addWidget(self.meter)

        # Status and timer
        self.status_lbl = label("Ready to record", "helpText")
        self.card.box.addWidget(self.status_lbl)

        layout.addWidget(self.card)

        # Action controls
        ctrl_row = QHBoxLayout()
        self.record_btn = QPushButton("  Start Recording")
        self.record_btn.setIcon(icons.icon("mic", size=15))
        self.record_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.record_btn.clicked.connect(self._toggle_record)
        ctrl_row.addWidget(self.record_btn)

        self.play_btn = QPushButton("  Listen back")
        self.play_btn.setIcon(icons.icon("play", size=15))
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._play_take)
        ctrl_row.addWidget(self.play_btn)

        ctrl_row.addStretch()

        self.next_btn = QPushButton("Next phrase  ")
        self.next_btn.setIcon(icons.icon("chevron-right", size=15))
        self.next_btn.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._on_next)
        ctrl_row.addWidget(self.next_btn)

        layout.addLayout(ctrl_row)

        # Cancel / Bottom
        bottom = QHBoxLayout()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        bottom.addStretch()
        bottom.addWidget(self.cancel_btn)
        layout.addLayout(bottom)

        # Timer for polling audio meter
        self.timer = QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self._poll_mic)

        self._show_step(0)

    def _show_step(self, idx: int) -> None:
        self.step_idx = idx
        phrase = ENROLLMENT_PHRASES[idx]
        self.step_badge.setText(f"Step {idx + 1} of {len(ENROLLMENT_PHRASES)}")
        self.phrase_title.setText(phrase["title"])
        self.phrase_text.setText(f"“{phrase['text']}”")

        has_take = phrase["id"] in self.takes
        self.play_btn.setEnabled(has_take)
        self.next_btn.setEnabled(has_take)
        if idx == len(ENROLLMENT_PHRASES) - 1 and has_take:
            self.next_btn.setText("Save profile")
        else:
            self.next_btn.setText("Next phrase  ")

        self.status_lbl.setText("Recorded." if has_take else "Press 'Start Recording' and speak.")
        self.meter.setValue(0)

    def _toggle_record(self) -> None:
        if not self.is_recording:
            # Stop any audio playback before recording to prevent mic echo/contamination
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
            # Start
            self.mic = MicRecorder()
            try:
                self.mic.start()
            except Exception as e:
                self.status_lbl.setText(f"Could not access microphone: {e}")
                return
            self.is_recording = True
            self._start_time = time.time()
            self.record_btn.setText("  Stop Recording")
            self.record_btn.setIcon(icons.icon("stop", size=15))
            self.play_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            self.status_lbl.setText("Listening… (press Stop when done)")
            self.timer.start()
        else:
            # Stop
            self.timer.stop()
            self.is_recording = False
            self.record_btn.setText("  Re-record")
            self.record_btn.setIcon(icons.icon("mic", size=15))
            raw = self.mic.stop() if self.mic else np.zeros(0, dtype=np.float32)
            self.mic = None
            self.meter.setValue(0)

            phrase = ENROLLMENT_PHRASES[self.step_idx]
            cleaned = clean_take_audio(raw)
            sec = len(cleaned) / SAMPLE_RATE

            if sec < 1.0:
                self.status_lbl.setText("Recording was too short. Please speak the phrase again.")
                self.play_btn.setEnabled(False)
                self.next_btn.setEnabled(False)
                return

            self.takes[phrase["id"]] = raw
            self.status_lbl.setText(f"Recorded ({sec:.1f} s). Listen back or proceed.")
            self.play_btn.setEnabled(True)
            self.next_btn.setEnabled(True)

            if self.step_idx == len(ENROLLMENT_PHRASES) - 1:
                self.next_btn.setText("Save profile")

    def _poll_mic(self) -> None:
        if not self.is_recording or not self.mic:
            return
        db = self.mic.level_db
        # Map -60dB..-10dB to 0..100
        val = int(max(0.0, min(100.0, (db + 60.0) * 2.0)))
        self.meter.setValue(val)
        dur = time.time() - self._start_time
        self.status_lbl.setText(f"Recording… {dur:.1f} s")

    def _play_take(self) -> None:
        phrase = ENROLLMENT_PHRASES[self.step_idx]
        raw = self.takes.get(phrase["id"])
        if raw is None:
            return

        def _play_thread():
            try:
                import sounddevice as sd

                cleaned = clean_take_audio(raw)
                sd.play(cleaned, samplerate=SAMPLE_RATE)
                sd.wait()
            except Exception as e:
                print(f"[VoiceEnroll] Playback error: {e}", file=sys.stderr)

        threading.Thread(target=_play_thread, daemon=True).start()

    def _on_next(self) -> None:
        if self.step_idx < len(ENROLLMENT_PHRASES) - 1:
            self._show_step(self.step_idx + 1)
        else:
            self._save_profile()

    def _save_profile(self) -> None:
        self.status_lbl.setText("Calculating voice embedding…")
        self.next_btn.setEnabled(False)
        self.record_btn.setEnabled(False)

        name = self.name_input.text().strip() or "Me"
        profile, err = build_voice_profile(name, self.takes, self.recognizer)

        if profile is None:
            self.status_lbl.setText(f"Enrollment failed: {err}")
            self.record_btn.setEnabled(True)
            self.next_btn.setEnabled(True)
            return

        self.enrolled.emit(profile)
        self.accept()

    def _cleanup_media(self) -> None:
        self.timer.stop()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        if self.is_recording and self.mic:
            self.mic.stop()
        self.is_recording = False
        self.mic = None

    def reject(self) -> None:
        self._cleanup_media()
        super().reject()

    def closeEvent(self, event) -> None:
        self._cleanup_media()
        super().closeEvent(event)


class TeamEnrollDialog(QDialog):
    """~15-second voiceprint enrollment for a team member."""

    enrolled = Signal(object)  # emits TeamVoiceprint

    TARGET_SEC = 15.0

    def __init__(self, recognizer: Optional[SpeakerRecognizer] = None, parent=None, default_name: str = ""):
        super().__init__(parent)
        self.recognizer = recognizer or SpeakerRecognizer()
        self.mic: Optional[MicRecorder] = None
        self.audio: Optional[np.ndarray] = None
        self.is_recording = False
        self._start_time = 0.0

        self.setWindowTitle("Enroll team member voice")
        self.setMinimumWidth(520)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        layout.addWidget(label("Team Member Voice Enrollment", size=18, bold=True))
        layout.addWidget(
            label(
                "Have the team member speak naturally for about 15 seconds (English, Nepali, or mixed). "
                "Just Notes stores a CAM++ voiceprint locally and only labels them when confident.",
                "helpText",
                wrap=True,
            )
        )

        name_row = QHBoxLayout()
        name_row.addWidget(label("Team member name:", bold=True))
        self.name_input = QLineEdit(default_name)
        self.name_input.setPlaceholderText("e.g. Prabhav")
        self.name_input.setMinimumWidth(220)
        name_row.addWidget(self.name_input, 1)
        layout.addLayout(name_row)

        card = Card()
        card.box.addWidget(
            label(
                "Sample prompt: \"Hi, I'm [Name]. Today we are reviewing our goals, action items, "
                "and deadlines for this week's sprint.\"",
                wrap=True,
            )
        )
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(6)
        card.box.addWidget(self.meter)
        self.status_lbl = label("Ready — aim for ~15 seconds of clear speech.", "helpText")
        card.box.addWidget(self.status_lbl)
        layout.addWidget(card)

        btns = QHBoxLayout()
        self.record_btn = button("Start ~15s recording", "primaryBtn", icon="mic", icon_color="#FFFFFF", on_click=self._toggle)
        self.save_btn = button("Save voiceprint", "primaryBtn", icon="check", icon_color="#FFFFFF", on_click=self._save)
        self.save_btn.setEnabled(False)
        btns.addWidget(self.record_btn)
        btns.addStretch()
        btns.addWidget(button("Cancel", on_click=self.reject))
        btns.addWidget(self.save_btn)
        layout.addLayout(btns)

        self.timer = QTimer(self, interval=60)
        self.timer.timeout.connect(self._poll)

    def _toggle(self) -> None:
        if not self.is_recording:
            try:
                self.mic = MicRecorder()
                self.mic.start()
            except Exception as e:
                self.status_lbl.setText(f"Microphone error: {e}")
                return
            self.is_recording = True
            self._start_time = time.time()
            self.record_btn.setText("Stop recording")
            self.save_btn.setEnabled(False)
            self.timer.start()
        else:
            self.is_recording = False
            self.timer.stop()
            if self.mic:
                self.audio = self.mic.stop()
                self.mic = None
            dur = len(self.audio) / SAMPLE_RATE if self.audio is not None else 0.0
            self.record_btn.setText("Record again")
            self.meter.setValue(0)
            self.status_lbl.setText(f"Recorded {dur:.1f}s. Ready to save.")
            self.save_btn.setEnabled(dur >= 1.2)

    def _poll(self) -> None:
        if not self.is_recording or not self.mic:
            return
        db = self.mic.level_db
        self.meter.setValue(int(max(0.0, min(100.0, (db + 60.0) * 2.0))))
        dur = time.time() - self._start_time
        self.status_lbl.setText(f"Recording… {dur:.1f}s / {self.TARGET_SEC:.0f}s")

    def _save(self) -> None:
        if self.audio is None:
            return
        name = self.name_input.text().strip()
        tv, err = save_team_voiceprint(name, self.audio, recognizer=self.recognizer, source="enrolled")
        if tv is None:
            self.status_lbl.setText(err)
            return
        self.enrolled.emit(tv)
        self.accept()

    def _cleanup_mic(self) -> None:
        self.timer.stop()
        if self.is_recording and self.mic:
            self.mic.stop()
        self.is_recording = False
        self.mic = None

    def reject(self) -> None:
        self._cleanup_mic()
        super().reject()

    def closeEvent(self, event) -> None:
        self._cleanup_mic()
        super().closeEvent(event)


def extract_quick_enroll_embedding(audio: np.ndarray, recognizer: SpeakerRecognizer) -> Optional[np.ndarray]:
    """Extract a normalized CAM++ embedding from a 2-5 second quick-enroll turn."""
    if audio is None or len(audio) < int(SAMPLE_RATE * 1.0):
        return None
    cleaned = clean_take_audio(np.asarray(audio, dtype=np.float32), sr=SAMPLE_RATE)
    if len(cleaned) < int(SAMPLE_RATE * 0.8):
        return None
    return recognizer.extract_embedding(cleaned)


class QuickEnrollDialog(QDialog):
    """Meeting-start quick enrollment: each attendee says their name in turn for this meeting."""

    def __init__(self, recognizer: Optional[SpeakerRecognizer] = None, parent=None, existing: Optional[Dict[str, np.ndarray]] = None):
        super().__init__(parent)
        self.recognizer = recognizer or SpeakerRecognizer()
        self.session_profiles: Dict[str, np.ndarray] = dict(existing or {})
        self.mic: Optional[MicRecorder] = None
        self.is_recording = False
        self._start_time = 0.0

        self.setWindowTitle("Quick enroll speakers for this meeting")
        self.setMinimumWidth(520)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        layout.addWidget(label("Quick Enroll Speakers", size=18, bold=True))
        layout.addWidget(
            label(
                "Have each person say their name and one short sentence (3–5 seconds) in turn. "
                "Just Notes links their voice to their name for this meeting.",
                "helpText",
                wrap=True,
            )
        )

        card = Card()
        row = QHBoxLayout()
        row.addWidget(label("Speaker name:", bold=True))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g. Prabhav")
        row.addWidget(self.name_input, 1)
        self.record_btn = button("Record turn", "primaryBtn", icon="mic", icon_color="#FFFFFF", on_click=self._toggle)
        row.addWidget(self.record_btn)
        card.box.addLayout(row)

        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(6)
        card.box.addWidget(self.meter)

        self.save_persistent = QCheckBox("Also save voiceprints for future meetings")
        self.save_persistent.setChecked(False)
        card.box.addWidget(self.save_persistent)

        self.status_lbl = label("Enter a name and press Record turn.", "helpText", wrap=True)
        card.box.addWidget(self.status_lbl)
        layout.addWidget(card)

        self.list_card = Card()
        self.list_box = self.list_card.box
        layout.addWidget(self.list_card)
        self._refresh_list()

        bottom = QHBoxLayout()
        bottom.addStretch()
        bottom.addWidget(button("Done", "primaryBtn", icon="check", icon_color="#FFFFFF", on_click=self.accept))
        layout.addLayout(bottom)

        self.timer = QTimer(self, interval=60)
        self.timer.timeout.connect(self._poll)

    def _refresh_list(self) -> None:
        from .widgets import clear

        clear(self.list_box)
        self.list_box.addWidget(eyebrow("Enrolled for this meeting"))
        if not self.session_profiles:
            self.list_box.addWidget(label("No speakers enrolled yet.", "helpText"))
            return
        for name in self.session_profiles:
            r = QHBoxLayout()
            r.addWidget(dot("#10B981", 8))
            r.addWidget(label(name, bold=True))
            r.addStretch()
            self.list_box.addLayout(r)

    def _toggle(self) -> None:
        if not self.is_recording:
            name = self.name_input.text().strip()
            if not name:
                self.status_lbl.setText("Please enter the speaker's name first.")
                return
            try:
                self.mic = MicRecorder()
                self.mic.start()
            except Exception as e:
                self.status_lbl.setText(f"Microphone error: {e}")
                return
            self.is_recording = True
            self._start_time = time.time()
            self.record_btn.setText("Stop & link voice")
            self.status_lbl.setText(f"Listening for {name}… say your name and a short sentence.")
            self.timer.start()
        else:
            self.is_recording = False
            self.timer.stop()
            audio = self.mic.stop() if self.mic else None
            self.mic = None
            self.record_btn.setText("Record turn")
            self.meter.setValue(0)
            name = self.name_input.text().strip()
            emb = extract_quick_enroll_embedding(audio, self.recognizer)
            if emb is None:
                self.status_lbl.setText("Too short or no voice features detected. Try speaking for 3–5 seconds.")
                return
            self.session_profiles[name] = emb
            if self.save_persistent.isChecked():
                save_team_voiceprint(name, emb, recognizer=self.recognizer, source="quick_enroll")
            self.status_lbl.setText(f"Linked {name}'s voice for this meeting. Ready for the next person.")
            self.name_input.clear()
            self._refresh_list()

    def _poll(self) -> None:
        if not self.is_recording or not self.mic:
            return
        db = self.mic.level_db
        self.meter.setValue(int(max(0.0, min(100.0, (db + 60.0) * 2.0))))
        dur = time.time() - self._start_time
        self.status_lbl.setText(f"Recording {self.name_input.text().strip()}… {dur:.1f}s")

    def _cleanup_mic(self) -> None:
        self.timer.stop()
        if self.is_recording and self.mic:
            self.mic.stop()
        self.is_recording = False
        self.mic = None

    def reject(self) -> None:
        self._cleanup_mic()
        super().reject()

    def closeEvent(self, event) -> None:
        self._cleanup_mic()
        super().closeEvent(event)

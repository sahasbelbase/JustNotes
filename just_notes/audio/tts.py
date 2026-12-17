"""On-device Text-to-Speech synthesis for reading notes aloud.

Uses macOS AVSpeechSynthesizer natively (zero-download, 180+ voices built-in, low latency),
with clean text normalization (stripping markdown symbols and timestamps so notes sound natural).
"""

from __future__ import annotations

import re
import threading
from typing import Callable, Optional

try:
    from AVFoundation import (
        AVSpeechBoundaryImmediate,
        AVSpeechSynthesizer,
        AVSpeechSynthesisVoice,
        AVSpeechUtterance,
    )
    import objc
    from Foundation import NSObject

    class _SynthDelegate(NSObject):
        def initWithOwner_(self, owner):
            self = objc.super(_SynthDelegate, self).init()
            if self is None:
                return None
            self._owner = owner
            return self

        def speechSynthesizer_didFinishSpeechUtterance_(self, synth, utterance):
            if self._owner:
                self._owner._on_synthesizer_finish()

        def speechSynthesizer_didCancelSpeechUtterance_(self, synth, utterance):
            if self._owner:
                self._owner._on_synthesizer_finish()

except ImportError:
    AVSpeechSynthesizer = None
    _SynthDelegate = None


def detect_language(text: str) -> str:
    """Auto-detect language: 'ne', 'en', or 'mixed' based on scripts present."""
    has_ne = bool(re.search(r"[\u0900-\u097F]", text or ""))
    has_en = bool(re.search(r"[A-Za-z]", text or ""))
    if has_ne and has_en:
        return "mixed"
    if has_ne:
        return "ne"
    return "en"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown headers, bullets, brackets, and raw timestamps for natural speech flow."""
    # Remove markdown headers (### Header)
    t = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    # Remove markdown bold/italics/backticks
    t = re.sub(r"[*_~`]", "", t)
    # Replace [mm:ss] or (mm:ss) timestamp references with empty space
    t = re.sub(r"[\(\[][0-9]{1,3}:[0-5][0-9][\)\]]", "", t)
    # Clean leading list dashes / bullets
    t = re.sub(r"^\s*[-*•]\s*", "", t, flags=re.MULTILINE)
    # Normalize whitespaces and dangling spaces before punctuation
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([.,!?;:])", r"\1", t).strip()
    return t


def note_to_speech_briefing(notes: dict, names: Optional[dict] = None) -> str:
    """Turn structured notes into a crisp, readable spoken summary."""
    from ..app.widgets import speaker_name, with_names

    names = names or {}
    parts: list[str] = []

    if notes.get("main_point"):
        parts.append(f"Main point: {with_names(notes['main_point'], names)}")

    if notes.get("summary"):
        parts.append(with_names(notes["summary"], names))

    decisions = notes.get("decisions") or []
    if decisions:
        dec_texts = [with_names(d.get("text", ""), names) for d in decisions if d.get("text")]
        if dec_texts:
            parts.append("Decisions: " + ". ".join(dec_texts) + ".")

    action_items = notes.get("action_items") or []
    if action_items:
        items = []
        for a in action_items:
            who = with_names(a.get("who") or "", names)
            what = with_names(a.get("what") or "", names)
            if who and what:
                items.append(f"{who}: {what}")
            elif what:
                items.append(what)
        if items:
            parts.append("Action items: " + ". ".join(items) + ".")

    return "\n\n".join(parts)


class SpeechSynthesizer:
    """Thread-safe speech synthesizer controlling on-device speech playback."""

    def __init__(self):
        self._lock = threading.RLock()
        self._synth = AVSpeechSynthesizer.new() if AVSpeechSynthesizer else None
        if self._synth and _SynthDelegate:
            self._delegate = _SynthDelegate.alloc().initWithOwner_(self)
            self._synth.setDelegate_(self._delegate)
        else:
            self._delegate = None
        self._speaking = False
        self._paused = False
        self._on_finish: Optional[Callable[[], None]] = None
        self._qt_bridge = None
        self._ensure_qt_bridge()

    def _ensure_qt_bridge(self) -> None:
        if self._qt_bridge is not None:
            return
        try:
            from PySide6.QtCore import QObject, QThread, Qt, Signal
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is None or QThread.currentThread() != app.thread():
                return

            class _FinishBridge(QObject):
                finished = Signal(object)

            bridge = _FinishBridge(app)
            bridge.finished.connect(lambda fn: fn(), Qt.ConnectionType.QueuedConnection)
            self._qt_bridge = bridge
        except Exception:
            pass

    @property
    def is_available(self) -> bool:
        return self._synth is not None

    def is_speaking(self) -> bool:
        if not self._synth:
            return False
        return bool(self._synth.isSpeaking()) and not self.is_paused()

    def is_paused(self) -> bool:
        if not self._synth:
            return False
        return bool(self._synth.isPaused())

    def speak(
        self,
        text: str,
        lang: str = "en",
        rate: float = 0.50,  # 0.50 is natural macOS speaking rate (0.0 to 1.0)
        on_finish: Optional[Callable[[], None]] = None,
    ) -> bool:
        if not self._synth:
            return False

        clean = clean_text_for_speech(text)
        if not clean:
            return False

        self._ensure_qt_bridge()

        with self._lock:
            # Clear previous finish callback before stopping to avoid old cancel firing
            self._on_finish = None
            if self._synth.isSpeaking():
                self._synth.stopSpeakingAtBoundary_(AVSpeechBoundaryImmediate)

            self._on_finish = on_finish
            utterance = AVSpeechUtterance.speechUtteranceWithString_(clean)
            utterance.setRate_(max(0.1, min(1.0, rate)))

            # Pick voice based on language
            voice = None
            if lang in ("ne", "mixed"):
                voice = AVSpeechSynthesisVoice.voiceWithLanguage_("ne-NP")
                if not voice:
                    voice = AVSpeechSynthesisVoice.voiceWithLanguage_("hi-IN")
            if not voice:
                voice = AVSpeechSynthesisVoice.voiceWithLanguage_("en-US")
                if not voice:
                    voice = AVSpeechSynthesisVoice.voiceWithLanguage_("en-GB")

            if voice:
                utterance.setVoice_(voice)

            self._synth.speakUtterance_(utterance)
            self._speaking = True
            self._paused = False

        return True

    def pause(self) -> None:
        if self._synth and self._synth.isSpeaking() and not self._synth.isPaused():
            self._synth.pauseSpeakingAtBoundary_(AVSpeechBoundaryImmediate)
            self._paused = True

    def resume(self) -> None:
        if self._synth and self._synth.isPaused():
            self._synth.continueSpeaking()
            self._paused = False

    def stop(self) -> None:
        if not self._synth:
            return
        with self._lock:
            if self._synth.isSpeaking():
                self._synth.stopSpeakingAtBoundary_(AVSpeechBoundaryImmediate)
            self._speaking = False
            self._paused = False
            cb = self._on_finish
            self._on_finish = None
        if cb:
            self._dispatch_finish(cb)

    def _on_synthesizer_finish(self) -> None:
        with self._lock:
            self._speaking = False
            self._paused = False
            cb = self._on_finish
            self._on_finish = None
        if cb:
            self._dispatch_finish(cb)

    def _dispatch_finish(self, cb: Callable[[], None]) -> None:
        try:
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            self._ensure_qt_bridge()
            if app and self._qt_bridge is not None:
                self._qt_bridge.finished.emit(cb)
            else:
                cb()
        except Exception:
            cb()

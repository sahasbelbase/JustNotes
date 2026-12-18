"""On-device Text-to-Speech synthesis for reading notes aloud.

Uses macOS AVSpeechSynthesizer natively (zero-download, 180+ voices built-in, low latency), and on
Windows / Linux Qt's QTextToSpeech with the system's own voices (also zero-download, free to ship),
with clean text normalization (stripping markdown symbols and timestamps so notes sound natural).
"""

from __future__ import annotations

import os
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


def _qt_speech(engine: Optional[str] = None):
    """Qt's text-to-speech where AVSpeech isn't available: Windows' built-in voices (WinRT/SAPI), Linux
    speech-dispatcher. Zero download. Must be made on the Qt main thread; None if there's no real engine."""
    try:
        from PySide6.QtCore import QCoreApplication, QThread
        from PySide6.QtTextToSpeech import QTextToSpeech
    except Exception:
        return None
    app = QCoreApplication.instance()
    if app is None or QThread.currentThread() != app.thread():
        return None
    engines = QTextToSpeech.availableEngines()
    engine = engine or os.environ.get("JUSTNOTES_TTS_ENGINE") or None  # tests set "mock": silent
    if engine is None:
        engine = next((e for e in engines if e != "mock"), None)
    if engine is None or engine not in engines:
        return None
    tts = QTextToSpeech(engine, app)
    return None if tts.state() == QTextToSpeech.State.Error else tts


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

    def __init__(self, qt_engine: Optional[str] = None):
        self._lock = threading.RLock()
        self._synth = AVSpeechSynthesizer.new() if AVSpeechSynthesizer else None
        if self._synth and _SynthDelegate:
            self._delegate = _SynthDelegate.alloc().initWithOwner_(self)
            self._synth.setDelegate_(self._delegate)
        else:
            self._delegate = None
        # Windows / Linux: Qt's speech with the system's own voices
        self._qt = None if self._synth else _qt_speech(qt_engine)
        self._qt_started = False  # a say() of ours reached Speaking, so its Ready means "finished"
        if self._qt is not None:
            self._qt.stateChanged.connect(self._on_qt_state)
        self._speaking = False
        self._paused = False
        self._on_finish: Optional[Callable[[], None]] = None
        self._qt_bridge = None
        self._ensure_qt_bridge()

    def _on_qt_state(self, state) -> None:
        from PySide6.QtTextToSpeech import QTextToSpeech

        if state == QTextToSpeech.State.Speaking:
            self._qt_started = True
        elif state in (QTextToSpeech.State.Ready, QTextToSpeech.State.Error) and self._qt_started:
            self._qt_started = False
            self._on_synthesizer_finish()

    def _qt_pick_voice(self, lang: str) -> None:
        """Nepali (else Hindi) voice for Nepali text if the system has one, else English, else the default.
        Qt lists voices per locale, so the locale is set first."""
        wanted = (["ne", "hi"] if lang in ("ne", "mixed") else []) + ["en_us", "en"]
        locales = self._qt.availableLocales()
        for prefix in wanted:
            for loc in locales:
                if loc.name().lower().startswith(prefix):
                    self._qt.setLocale(loc)
                    voices = self._qt.availableVoices()
                    if voices:
                        self._qt.setVoice(voices[0])
                    return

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
        return self._synth is not None or self._qt is not None

    def is_speaking(self) -> bool:
        if self._qt is not None:
            from PySide6.QtTextToSpeech import QTextToSpeech

            return self._qt.state() in (QTextToSpeech.State.Speaking, QTextToSpeech.State.Synthesizing)
        if not self._synth:
            return False
        return bool(self._synth.isSpeaking()) and not self.is_paused()

    def is_paused(self) -> bool:
        if self._qt is not None:
            from PySide6.QtTextToSpeech import QTextToSpeech

            return self._qt.state() == QTextToSpeech.State.Paused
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
        if not self._synth and self._qt is None:
            return False

        clean = clean_text_for_speech(text)
        if not clean:
            return False
        # The notes are written in English even for a Nepali meeting: read English text with an English voice.
        if detect_language(clean) == "en":
            lang = "en"

        self._ensure_qt_bridge()

        if self._qt is not None:
            from PySide6.QtTextToSpeech import QTextToSpeech

            with self._lock:
                self._on_finish = None
                self._qt_started = False
                if self._qt.state() != QTextToSpeech.State.Ready:
                    self._qt.stop(QTextToSpeech.BoundaryHint.Immediate)
                self._on_finish = on_finish
                self._qt_pick_voice(lang)
                self._qt.setRate(max(-1.0, min(1.0, (rate - 0.5) * 2)))  # 0.5 = natural, as on macOS
                self._qt.say(clean)
                self._speaking = True
                self._paused = False
            return True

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
        if self._qt is not None:
            from PySide6.QtTextToSpeech import QTextToSpeech

            if self.is_speaking():
                self._qt.pause(QTextToSpeech.BoundaryHint.Immediate)
                self._paused = True
            return
        if self._synth and self._synth.isSpeaking() and not self._synth.isPaused():
            self._synth.pauseSpeakingAtBoundary_(AVSpeechBoundaryImmediate)
            self._paused = True

    def resume(self) -> None:
        if self._qt is not None:
            if self.is_paused():
                self._qt.resume()
                self._paused = False
            return
        if self._synth and self._synth.isPaused():
            self._synth.continueSpeaking()
            self._paused = False

    def stop(self) -> None:
        if not self._synth and self._qt is None:
            return
        with self._lock:
            if self._qt is not None:
                from PySide6.QtTextToSpeech import QTextToSpeech

                self._qt_started = False  # our own stop: the finish callback is sent below, once
                if self._qt.state() != QTextToSpeech.State.Ready:
                    self._qt.stop(QTextToSpeech.BoundaryHint.Immediate)
            elif self._synth.isSpeaking():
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

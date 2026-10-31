"""What happens after Stop: keep the recording, save the transcript, write the notes. All on this Mac.

Nepali and mixed speech is translated to English first, by Just Talk's own model (v6.2, trained to
translate Nepali and Nepali-English dictation), a few sentences at a time. Read directly, a 4B notes
model turned "रामले मन्डेसम्म डकुमेन्टेसन अपडेट गर्ने" (Ram updates the docs by Monday) into "until
the mandate ends" and invented a decision. The transcript the user sees keeps what was said.

A note is saved as soon as recording stops (status "writing"), so nothing is lost if the notes model
fails or the app quits; the notes are added when they are ready ("ready") or the failure is kept
("failed") so the user can try again.
"""

from __future__ import annotations

import sys
import threading
import time
import wave
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from .ai.local_model import MODEL_FILE as TRANSLATOR_FILE
from .ai.local_model import LocalModel
from .live import SAMPLE_RATE, Line
from .stt.mixed import MIXED_TRANSLATE_MAX_WORDS
from .text.scoring import has_devanagari
from .notes.apple_fm import APPLE_MODEL_NAME, AppleModel, is_apple_fm_available
from .notes.numbers import numbers_and_dates
from .notes.summarize import NotesError, NotesModel, extras, summarize
from .paths import app_data_dir, model_home
from .settings import NOTES_MODEL_PREFERENCE, Settings
from .store import Store


def recordings_dir() -> Path:
    return app_data_dir() / "recordings"


def save_audio(note_id: int, audio: np.ndarray) -> Path:
    """16 kHz mono 16-bit WAV: what the speech engines heard."""
    path = recordings_dir() / f"{note_id}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1 - 2 ** -15) * 2 ** 15).astype("<i2").tobytes())
    return path


def notes_model_path(settings: Settings) -> Optional[Path]:
    """The chosen notes model, else the first preferred one on this Mac (own models, then Just Talk's)."""
    if settings.notes_model == APPLE_MODEL_NAME:
        return Path(APPLE_MODEL_NAME) if is_apple_fm_available() else None

    for name in ([settings.notes_model] if settings.notes_model else []) + list(NOTES_MODEL_PREFERENCE):
        path = model_home(f"local-ai/{name}") / "local-ai" / name
        if path.exists():
            return path

    if not settings.notes_model and is_apple_fm_available():
        return Path(APPLE_MODEL_NAME)

    return None


class NotesWriter:
    """Keeps one notes model loaded between meetings (loading takes a few seconds and GBs of memory),
    and frees it after IDLE_SEC without use."""

    IDLE_SEC = 600

    def __init__(self):
        self._model: Optional[object] = None
        self._translator: Optional[LocalModel] = None
        self._lock = threading.Lock()
        self._last_used = 0.0

    def write(self, path: Path, transcript: List[dict]) -> tuple:
        """(notes, model file name)."""
        with self._lock:
            if self._model is None or getattr(self._model, "path", None) != path:
                if self._model is not None and hasattr(self._model, "close"):
                    self._model.close()
                self._model = None
                if str(path) == APPLE_MODEL_NAME:
                    self._model = AppleModel()
                else:
                    self._model = NotesModel(path)
            self._last_used = time.time()
            english = self.english(transcript)
            mode = "chunked" if str(path) == APPLE_MODEL_NAME else "single"
            try:
                data = summarize(self._model, english, mode=mode).data
            except ValueError as e:  # longer than one call can read: read it in parts
                if "doesn't fit" not in str(e):
                    raise
                data = summarize(self._model, english, "chunked").data
            try:
                data.update(extras(self._model, english)[0])
            except (NotesError, ValueError) as e:  # the core notes are still worth keeping
                print(f"[Notes] main point and topics: {e}", file=sys.stderr)
            data["numbers"] = numbers_and_dates(transcript)  # from what was said, not from a model
            self._last_used = time.time()
            return data, path.name

    def english(self, transcript: List[dict]) -> List[dict]:
        """The turns in English for the notes model. A run the translator can't do keeps the words as said."""
        if not any(has_devanagari(t["text"]) for t in transcript):
            return transcript
        if self._translator is None:
            self._translator = LocalModel(model_home(f"local-ai/{TRANSLATOR_FILE}"))
        out = []
        for t in transcript:
            if not has_devanagari(t["text"]):
                out.append(t)
                continue
            parts = []
            for run in sentence_runs(t["text"]):
                text, ok, _ = self._translator.run("translate", run)
                parts.append(text if ok and text else run)
            out.append({**t, "text": " ".join(parts), "lang": "en"})
        return out

    def unload_if_idle(self) -> None:
        with self._lock:
            if self._model is not None and time.time() - self._last_used > self.IDLE_SEC:
                if hasattr(self._model, "close"):
                    self._model.close()
                self._model = None
                if self._translator is not None:
                    self._translator = None


def sentence_runs(text: str, max_words: int = MIXED_TRANSLATE_MAX_WORDS) -> List[str]:
    """Whole sentences, joined up to max_words: the translator drops sentences from long input."""
    import re

    sentences = [x for x in re.split(r"(?<=[।?!.])\s+", text.strip()) if x]
    runs: List[str] = []
    for sentence in sentences:
        words = sentence.split()
        while len(words) > max_words:  # one very long sentence: cut it
            runs.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if runs and len(runs[-1].split()) + len(words) <= max_words:
            runs[-1] += " " + " ".join(words)
        elif words:
            runs.append(" ".join(words))
    return runs


def finish_recording(store: Store, note_id: int, audio: np.ndarray, lines: List[Line], settings: Settings,
                     writer: NotesWriter, progress: Callable[[str], None] = lambda _: None) -> None:
    """Saves the transcript (and audio, if kept), then writes the notes. Runs on a worker thread.
    The transcript is kept stretch by stretch (cut at pauses): each is translated on its own, because
    joined together the translator blends unrelated sentences. Screens join a speaker's stretches."""
    transcript = [line.as_dict() for line in lines]
    languages = set()
    for t in transcript:
        languages |= {"en", "ne"} if t["lang"] == "mixed" else {t["lang"]}
    speakers = sorted({t["speaker"] for t in transcript})
    fields = {"transcript": transcript, "duration": round(len(audio) / SAMPLE_RATE, 1), "languages": sorted(languages),
              "speakers": {s: "" for s in speakers}, "status": "writing", "kind": "memo" if len(speakers) <= 1 else "meeting"}
    if settings.keep_audio != "never":
        fields["audio"] = str(save_audio(note_id, audio))
    store.update(note_id, **fields)
    if not transcript:
        store.update(note_id, status="ready", notes={"summary": "Nothing was heard.", "key_points": [], "decisions": [], "action_items": []})
        return
    path = notes_model_path(settings)
    if path is None:
        store.update(note_id, status="failed")
        progress("No notes model on this Mac yet")
        return
    write_notes(store, note_id, transcript, path, writer, progress)


def rewrite_notes(store: Store, note_id: int, settings: Settings, writer: NotesWriter,
                  progress: Callable[[str], None] = lambda _: None) -> None:
    """"Write the notes again" (or "Try again" after a failure), from the saved transcript."""
    note = store.get(note_id)
    path = notes_model_path(settings)
    if note is None or not note["transcript"] or path is None:
        return
    store.update(note_id, status="writing")
    write_notes(store, note_id, note["transcript"], path, writer, progress)


def write_notes(store: Store, note_id: int, transcript: List[dict], path: Path, writer: NotesWriter,
                progress: Callable[[str], None]) -> None:
    progress("Writing notes")
    try:
        notes, model_name = writer.write(path, transcript)
        store.update(note_id, notes=notes, notes_model=model_name, status="ready")
        progress("Notes ready")
    except (NotesError, ValueError) as e:
        print(f"[Notes] {note_id}: {e}", file=sys.stderr)
        store.update(note_id, status="failed")
        progress("Couldn't write notes")

"""What happens after Stop: keep the recording, save the transcript, write the notes. All on this Mac.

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

from .live import SAMPLE_RATE, Line, turns
from .notes.summarize import NotesError, NotesModel, summarize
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
    for name in ([settings.notes_model] if settings.notes_model else []) + list(NOTES_MODEL_PREFERENCE):
        path = model_home(f"local-ai/{name}") / "local-ai" / name
        if path.exists():
            return path
    return None


class NotesWriter:
    """Keeps one notes model loaded between meetings (loading takes a few seconds and GBs of memory),
    and frees it after IDLE_SEC without use."""

    IDLE_SEC = 600

    def __init__(self):
        self._model: Optional[NotesModel] = None
        self._lock = threading.Lock()
        self._last_used = 0.0

    def write(self, path: Path, transcript: List[dict]) -> tuple:
        """(notes, model file name)."""
        with self._lock:
            if self._model is None or self._model.path != path:
                self._model = None
                self._model = NotesModel(path)
            self._last_used = time.time()
            notes = summarize(self._model, transcript)
            self._last_used = time.time()
            return notes.data, path.name

    def unload_if_idle(self) -> None:
        with self._lock:
            if self._model is not None and time.time() - self._last_used > self.IDLE_SEC:
                self._model = None


def finish_recording(store: Store, note_id: int, audio: np.ndarray, lines: List[Line], settings: Settings,
                     writer: NotesWriter, progress: Callable[[str], None] = lambda _: None) -> None:
    """Saves the transcript (and audio, if kept), then writes the notes. Runs on a worker thread."""
    transcript = turns(lines)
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

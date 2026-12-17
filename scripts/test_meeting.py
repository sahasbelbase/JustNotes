#!/usr/bin/env python3
"""Compare transcripts and generated notes on a recorded meeting.

Usage:
  uv run python scripts/test_meeting.py --list
  uv run python scripts/test_meeting.py 1
  uv run python scripts/test_meeting.py 1 --saved-only
  uv run python scripts/test_meeting.py 1 --cloud --glossary "Wispr Flow, Graph API"
  uv run python scripts/test_meeting.py ~/Documents/JustNotes-lab/ami/meetings/ES2004a.json --local
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from just_notes.notes.summarize import format_transcript, speaker_display_name, to_markdown
from just_notes.pipeline import NotesWriter, notes_model_path
from just_notes.settings import Settings
from just_notes.store import Store


def _load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != 16000 and len(audio) > 0:
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, int(round(len(audio) * 16000 / sr)), endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


def _load_meeting(target: str, db_path: Optional[Path] = None) -> Tuple[str, List[dict], dict, Optional[dict], str]:
    """Return (title, transcript_turns, speakers_map, saved_notes_or_none, saved_model)."""
    p = Path(target).expanduser()
    if p.exists() and p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        title = data.get("title") or data.get("id") or p.stem
        turns = data.get("turns") or data.get("transcript") or []
        speakers = data.get("roles") or data.get("speakers") or {}
        return title, turns, speakers, data.get("notes") if isinstance(data.get("notes"), dict) else None, ""

    if p.exists() and p.suffix.lower() == ".wav":
        from just_notes.audio.speaker_recognizer import SpeakerRecognizer
        from just_notes.live import LiveTranscriber, Speakers, english_engine
        from just_notes.paths import model_home
        from just_notes.stt.kriti_engine import KritiEngine

        audio = _load_wav_16k_mono(p)
        settings = Settings.load()
        kriti = KritiEngine(model_home("kriti-onnx-v1"))
        kriti = kriti if kriti.load() else None
        eng, _ = english_engine(ask=False)
        rec = SpeakerRecognizer()
        speakers = Speakers(rec) if rec.is_available() else None
        live = LiveTranscriber(kriti=kriti, english=eng, speakers=speakers, language=settings.language)
        lines = live.finish(audio)
        turns = [l.as_dict() for l in lines]
        spk_map = {t["speaker"]: "" for t in turns}
        return p.stem, turns, spk_map, None, ""

    store = Store(db_path)
    try:
        note_id = int(target)
    except ValueError as e:
        store.close()
        raise SystemExit(f"Target must be a numeric note ID or an existing .json/.wav file: {target}") from e
    note = store.get(note_id)
    store.close()
    if note is None:
        raise SystemExit(f"Note ID {note_id} not found in {store.path}")
    return (
        note["title"],
        note.get("transcript") or [],
        note.get("speakers") or {},
        note.get("notes"),
        note.get("notes_model") or "",
    )


def build_report(
    target: str,
    db_path: Optional[Path] = None,
    saved_only: bool = False,
    force_cloud: Optional[bool] = None,
    glossary: Optional[str] = None,
    writer: Optional[NotesWriter] = None,
) -> str:
    title, turns, speakers, saved_notes, saved_model = _load_meeting(target, db_path=db_path)
    named_turns = [{**t, "speaker": speaker_display_name(t["speaker"], speakers)} for t in turns]

    if saved_only:
        notes = saved_notes or {"summary": "(No saved notes yet)"}
        model_name = saved_model or "saved"
    else:
        settings = Settings.load()
        if force_cloud is True:
            settings.cloud_ai = True
        elif force_cloud is False:
            settings.cloud_ai = False
        if glossary is not None:
            settings.names_and_words = glossary
        local_path = notes_model_path(settings)
        notes, model_name = (writer or NotesWriter()).write(local_path, named_turns, settings=settings)

    out = [
        f"=== MEETING: {title} ===",
        "",
        "=== TRANSCRIPT ===",
        format_transcript(named_turns) or "(empty)",
        "",
        f"=== NOTES (model: {model_name}) ===",
        to_markdown(notes, title).rstrip(),
    ]
    return "\n".join(out) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Print transcript and generated notes for a recorded Just Notes meeting.")
    parser.add_argument("target", nargs="?", help="Note ID from notes.sqlite, or path to a .json / .wav recording")
    parser.add_argument("--list", action="store_true", help="List recorded meetings in notes.sqlite")
    parser.add_argument("--db", type=Path, default=None, help="Path to notes.sqlite")
    parser.add_argument("--saved-only", action="store_true", help="Print saved transcript and notes without calling a model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cloud", action="store_true", help="Force Cloud LLM (uses saved API key and model)")
    mode.add_argument("--local", action="store_true", help="Force local offline model")
    parser.add_argument("--glossary", type=str, default=None, help="Override custom glossary terms")
    args = parser.parse_args(argv)

    if args.list:
        store = Store(args.db)
        rows = store.list()
        store.close()
        if not rows:
            print(f"No meetings found in {store.path}")
            return 0
        for r in rows:
            print(f"{r['id']:>3} | {r['status']:<10} | {r['duration']:>6.1f}s | {r['title']}")
        return 0

    if not args.target:
        parser.print_help()
        return 1

    force_cloud = True if args.cloud else (False if args.local else None)
    print(
        build_report(
            args.target,
            db_path=args.db,
            saved_only=args.saved_only,
            force_cloud=force_cloud,
            glossary=args.glossary,
        ),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

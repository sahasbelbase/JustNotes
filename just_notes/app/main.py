"""Start Just Notes:  PYTHONPATH=. .venv/bin/python -m just_notes.app.main

    --selftest <wav> [report.json]
        run the whole recording-to-notes flow on a WAV file instead of the microphone, with no window,
        in a throwaway library, and print (or save) what came out. For checking a built app: it uses
        the same engines and models the app does. It never asks for permissions.
"""

from __future__ import annotations

import json
import sys
import time


def selftest(wav: str, report_path: str = "") -> int:
    import tempfile
    from math import gcd
    from pathlib import Path

    import numpy as np
    from scipy.signal import resample_poly

    from .. import pipeline
    from ..audio.speaker_recognizer import SpeakerRecognizer
    from ..live import LiveTranscriber, Speakers, english_engine
    from ..paths import model_home
    from ..settings import Settings
    from ..store import Store
    from ..stt.kriti_engine import KritiEngine
    from ..voice_files import read_wav

    audio, sr = read_wav(Path(wav))
    if sr != 16000:
        g = gcd(16000, sr)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    report = {"audio_sec": round(len(audio) / 16000, 1)}
    kriti = KritiEngine(model_home("kriti-onnx-v1"))
    report["kriti"] = bool(kriti.load())
    english, report["english"] = english_engine(ask=False)
    recognizer = SpeakerRecognizer()
    live = LiveTranscriber(kriti, english, Speakers(recognizer) if recognizer.is_available() else None, "mixed")
    started = time.time()
    for end in range(16000 * 3, len(audio), 24000):  # fed every 1.5 s, as while recording
        live.feed(audio[:end])
    lines = live.finish(audio)
    report["transcript_sec"] = round(time.time() - started, 1)
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "selftest.sqlite")
        note_id = store.add("Self-test", status="transcribing")
        settings = Settings(keep_audio="never")
        started = time.time()
        pipeline.finish_recording(store, note_id, audio, lines, settings, pipeline.NotesWriter())
        note = store.get(note_id)
        store.close()
    report.update(notes_sec=round(time.time() - started, 1), status=note["status"], notes_model=note["notes_model"],
                  speakers=sorted(note["speakers"] or {}), lines=[f"{l.speaker} [{l.lang}] {l.text}" for l in lines],
                  notes=note["notes"])
    text = json.dumps(report, ensure_ascii=False, indent=1)
    print(text)
    if report_path:
        Path(report_path).write_text(text, encoding="utf-8")
    return 0 if note["status"] == "ready" else 1


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")

    from PySide6.QtWidgets import QApplication

    from ..settings import Settings
    from ..store import Store
    from .theme import ThemeManager
    from .widgets import app_icon
    from .window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Just Notes")
    app.setOrganizationName("Just Notes")
    app.setWindowIcon(app_icon())
    settings = Settings.load()
    ThemeManager.apply_theme(app, settings.appearance)
    window = MainWindow(Store(), settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

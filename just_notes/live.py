"""Speech to timed transcript lines while recording, on this Mac.

The recording is cut at pauses into stretches of at most 8 seconds (EarlyPieces), and each stretch
is recognized as soon as it can no longer change, so the transcript grows while people talk and
only the last few seconds are left when they stop.

Languages, per recording:
- "mixed": Just Talk's Mixed routing. Apple's English where Apple was sure and heard the same
  sounds as Kriti, Kriti's Devanagari elsewhere. Apple speech needs the built Mac app (it asks
  for permission); run from source, Whisper stands in for Apple's English.
- "ne": Kriti only.  "en": Apple (or Whisper) only.

Who is talking: each stretch gets a CAM++ voice embedding and joins the closest speaker heard so far,
or starts a new one ("S1", "S2", ...). Stretches cut at pauses usually hold one speaker; two people
talking over each other land with whoever is louder.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .stt.long_form import EarlyPieces
from .stt.mixed import MIXED_PIECE_SEC, MixedTranscriber

SAMPLE_RATE = 16000
# CAM++ cosine for "same voice", measured on four 4-minute stretches of AMI meetings (lab/speakers/check.py):
# at 0.5, 96% of speech sat in a group whose main speaker was talking and 92% of each person's speech
# in their own main group, with a few small extra groups (6 found for 4 people). Folding groups under
# 4% of the talking into the closest voice merged a real person who spoke briefly, which is a silent
# mistake; an extra group is a visible one that naming fixes (two groups given one name become one).
SAME_SPEAKER = 0.5
SMALL_GROUP = 0.02  # when the recording ends, crumbs smaller than this join the closest voice
MIN_SPEAKER_SEC = 1.0  # shorter stretches are too short for a voice embedding: they go with the previous speaker


@dataclass
class Line:
    start: float  # seconds
    end: float
    text: str
    lang: str  # "en" | "ne"
    speaker: str  # "S1", "S2", ...

    def as_dict(self) -> dict:
        return {"speaker": self.speaker, "start": round(self.start, 2), "end": round(self.end, 2), "text": self.text, "lang": self.lang}


class Speakers:
    """Online clustering of voice embeddings into S1, S2, ... in order of first appearance."""

    def __init__(
        self,
        recognizer,
        threshold: float = SAME_SPEAKER,
        enrolled_name: str = "",
        enrolled_emb: Optional[np.ndarray] = None,
    ):
        self.recognizer = recognizer
        self.threshold = threshold
        self.enrolled_name = enrolled_name
        self.enrolled_emb = enrolled_emb
        self.centroids: List[np.ndarray] = []
        self.counts: List[int] = []
        self.seconds: List[tuple] = []  # (group, seconds) per stretch
        self._last = 0

    def assign(self, piece: np.ndarray) -> str:
        if len(piece) < MIN_SPEAKER_SEC * SAMPLE_RATE or self.recognizer is None:
            return f"S{self._last + 1}" if self.centroids else "S1"
        emb = self.recognizer.extract_embedding(piece)
        if emb is None:
            return f"S{self._last + 1}" if self.centroids else "S1"
        sims = [float(np.dot(emb, c / np.linalg.norm(c))) for c in self.centroids]
        if sims and max(sims) >= self.threshold:
            i = int(np.argmax(sims))
            self.centroids[i] = self.centroids[i] + emb
            self.counts[i] += 1
        else:
            self.centroids.append(emb.copy())
            self.counts.append(1)
            i = len(self.centroids) - 1
        self._last = i
        self.seconds.append((i, len(piece) / SAMPLE_RATE))
        return f"S{i + 1}"

    def final_names(self) -> dict:
        """{"S3": "S1", ...}: groups with less than SMALL_GROUP of the talking folded into the closest
        bigger voice, then renumbered in order of first appearance. Matches enrolled voice profile if present."""
        talk = [0.0] * len(self.centroids)
        for i, secs in self.seconds:
            talk[i] += secs
        total = sum(talk) or 1.0
        big = [i for i, t in enumerate(talk) if t / total >= SMALL_GROUP] or list(range(len(talk)))
        unit = [c / np.linalg.norm(c) for c in self.centroids]
        target = {i: i if i in big else max(big, key=lambda b: float(np.dot(unit[i], unit[b]))) for i in range(len(talk))}
        order = []
        for i in range(len(talk)):
            if target[i] not in order:
                order.append(target[i])

        # Match primary centroids against enrolled user voice profile
        enrolled_target = None
        if self.enrolled_emb is not None and len(self.enrolled_emb) > 0 and unit:
            enr_norm = self.enrolled_emb / np.linalg.norm(self.enrolled_emb)
            if len(enr_norm) == len(unit[0]):
                sims = [float(np.dot(unit[b], enr_norm)) for b in order]
                if sims and max(sims) >= self.threshold:
                    enrolled_target = order[int(np.argmax(sims))]

        mapping = {}
        for i in range(len(talk)):
            tgt = target[i]
            if enrolled_target is not None and tgt == enrolled_target:
                mapping[f"S{i + 1}"] = self.enrolled_name or "Me"
            else:
                mapping[f"S{i + 1}"] = f"S{order.index(tgt) + 1}"
        return mapping


class WhisperEnglish:
    """Whisper as the English side of Mixed routing when Apple speech isn't available (run from source).
    Same call as Apple's engine: word probabilities go into `confidences`."""

    def __init__(self, model_dir: str):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_dir, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray, language: str = "en", confidences: Optional[list] = None, **_) -> str:
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1, word_timestamps=True,
                                            condition_on_previous_text=False, temperature=0.0)
        words = [w for s in segments for w in (s.words or [])]
        if confidences is not None:
            confidences.extend(w.probability for w in words)
        return "".join(w.word for w in words).strip()


class LiveTranscriber:
    """Feed it the whole recording so far (16 kHz float32) as often as you like; read lines()."""

    def __init__(self, kriti=None, english=None, speakers: Optional[Speakers] = None, language: str = "mixed"):
        if language not in ("mixed", "ne", "en"):
            raise ValueError(language)
        if language in ("mixed", "ne") and kriti is None:
            raise ValueError("Nepali needs Kriti")
        if language == "en" and english is None:
            raise ValueError("English needs Apple speech or Whisper")
        self.kriti, self.english, self.speakers, self.language = kriti, english, speakers, language
        self.mixed = MixedTranscriber(english, kriti) if english is not None and kriti is not None else None
        self.pieces = EarlyPieces(self._piece, max_piece_sec=MIXED_PIECE_SEC)
        self._lock = threading.Lock()

    def _piece(self, piece: np.ndarray) -> tuple:
        """(english, confidence, devanagari, speaker) for one stretch."""
        if not len(piece) or float(np.max(np.abs(piece))) < 0.002:
            return "", 0.0, "", ""
        speaker = self.speakers.assign(piece) if self.speakers is not None else "S1"
        if self.language == "en":
            return (self.english.transcribe(piece, language="en", confidences=[]) or "").strip(), 1.0, "", speaker
        if self.language == "ne" or self.mixed is None:
            return "", 0.0, (self.kriti.transcribe(piece, language="ne") or "").strip(), speaker
        english, confidence, devanagari = self.mixed.piece(piece)
        return english, confidence, devanagari, speaker

    def feed(self, audio: np.ndarray) -> None:
        with self._lock:
            self.pieces.update(audio)

    def finish(self, audio: np.ndarray) -> List[Line]:
        """All lines, with small speaker groups folded into the closest voice."""
        with self._lock:
            lines = self._lines(self.pieces.finish(audio))
        names = self.speakers.final_names() if self.speakers is not None else {}
        for line in lines:
            line.speaker = names.get(line.speaker, line.speaker)
        return lines

    def lines(self) -> List[Line]:
        return self._lines(self.pieces.results())

    def _lines(self, results: list) -> List[Line]:
        out = []
        for start, end, (english, confidence, devanagari, speaker) in results:
            if self.language == "en":
                text, lang = english, "en"
            elif self.language == "ne" or self.mixed is None:
                text, lang = devanagari, "ne"
            else:
                seg = MixedTranscriber.timed_segments([(start, end, (english, confidence, devanagari))])
                text, lang = (seg[0][2], seg[0][3]) if seg else ("", "ne")
            if text:
                out.append(Line(start / SAMPLE_RATE, end / SAMPLE_RATE, text, lang, speaker))
        return out


def turns(lines: List, max_gap: float = 2.0) -> List[dict]:
    """Consecutive lines (Line objects or their dicts) from one speaker joined into turns, for reading."""
    out: List[dict] = []
    for line in lines:
        d = line.as_dict() if isinstance(line, Line) else dict(line)
        if out and out[-1]["speaker"] == d["speaker"] and d["start"] - out[-1]["end"] <= max_gap:
            out[-1]["end"] = d["end"]
            out[-1]["text"] += " " + d["text"]
            if out[-1]["lang"] != d["lang"]:
                out[-1]["lang"] = "mixed"
        else:
            out.append(d)
    return out


def ask_speech_permission(wait_sec: float = 120.0) -> int:
    """Show macOS's speech recognition prompt and wait for the answer (3 = allowed)."""
    import Speech

    answered = threading.Event()
    result = {"status": 0}

    def handler(status):
        result["status"] = int(status)
        answered.set()

    Speech.SFSpeechRecognizer.requestAuthorization_(handler)
    answered.wait(wait_sec)
    return result["status"]


def english_engine(log=sys.stderr, ask: bool = True):
    """Apple speech when this is the built app and it may listen (asking once if `ask`), else Whisper
    small.en if its model is on this Mac, else None."""
    try:
        import Speech

        from .stt.mac_native_engine import MacNativeSTTEngine

        # Without permission (run from Terminal, or the user said no) Apple answers nothing and each
        # stretch waits about 20 s for it, so check first. 0 = not asked yet, 3 = authorized.
        status = Speech.SFSpeechRecognizer.authorizationStatus()
        # Only the built app, opened by macOS (its parent is launchd), may ask. Started from Terminal,
        # macOS treats Terminal as the one asking and kills the app for lacking a usage description.
        if status == 0 and ask and getattr(sys, "frozen", False) and os.getppid() == 1:
            status = ask_speech_permission()
        if status == 3:
            apple = MacNativeSTTEngine()
            if apple.is_available() and apple.load():
                return apple, "Apple speech"
        else:
            print("[Live] Apple speech isn't allowed for this process: using Whisper for English", file=log)
    except Exception as e:  # not on a Mac
        print(f"[Live] Apple speech unavailable: {e}", file=log)
    try:
        from .paths import model_home

        folder = model_home("small.en") / "small.en"
        if folder.exists():
            return WhisperEnglish(str(folder)), "Whisper small.en"
    except Exception as e:
        print(f"[Live] Whisper unavailable: {e}", file=log)
    return None, ""

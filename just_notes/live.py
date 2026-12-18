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
from typing import Dict, List, Optional, Sequence

import numpy as np

from .audio.diarize import OVERLAPPING_LABEL, detect_speaker_changes, is_overlapping_speech
from .audio.source import AudioChunk, AudioSource
from .audio.voice_profile import match_voiceprint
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
    """Online clustering of voice embeddings + matching against enrolled team voiceprints."""

    def __init__(
        self,
        recognizer,
        threshold: float = SAME_SPEAKER,
        enrolled_name: str = "",
        enrolled_emb: Optional[np.ndarray] = None,
        enrolled_profiles: Optional[Dict[str, np.ndarray]] = None,
        match_threshold: float = 0.62,
    ):
        self.recognizer = recognizer
        self.threshold = threshold
        self.enrolled_name = enrolled_name
        self.enrolled_emb = enrolled_emb
        self.enrolled_profiles: Dict[str, np.ndarray] = dict(enrolled_profiles or {})
        self.match_threshold = match_threshold
        self.centroids: List[np.ndarray] = []
        self.counts: List[int] = []
        self.matched_names: List[Optional[str]] = []
        self.seconds: List[tuple] = []  # (group, seconds) per stretch
        self._last = 0
        self._last_label = "U1" if self.enrolled_profiles else "S1"

    def _prefix(self) -> str:
        return "U" if self.enrolled_profiles else "S"

    def add_enrolled(self, name: str, emb: np.ndarray) -> None:
        arr = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-6:
            self.enrolled_profiles[name] = (arr / norm).astype(np.float32)

    def assign(self, piece: np.ndarray) -> str:
        if len(piece) < MIN_SPEAKER_SEC * SAMPLE_RATE or self.recognizer is None:
            return self._last_label
        emb = self.recognizer.extract_embedding(piece)
        if emb is None:
            return self._last_label

        if is_overlapping_speech(
            piece,
            self.recognizer,
            enrolled_profiles=self.enrolled_profiles,
            centroids=self.centroids,
            seg_emb=emb,
        ):
            return OVERLAPPING_LABEL

        if self.enrolled_profiles:
            matched, _ = match_voiceprint(emb, self.enrolled_profiles, threshold=self.match_threshold)
            if matched:
                self._last_label = matched
                return matched

        sims = [float(np.dot(emb, c / np.linalg.norm(c))) for c in self.centroids]
        if sims and max(sims) >= self.threshold:
            i = int(np.argmax(sims))
            self.centroids[i] = self.centroids[i] + emb
            self.counts[i] += 1
        else:
            self.centroids.append(emb.copy())
            self.counts.append(1)
            self.matched_names.append(None)
            i = len(self.centroids) - 1
        self._last = i
        self.seconds.append((i, len(piece) / SAMPLE_RATE))
        label_ = f"{self._prefix()}{i + 1}"
        self._last_label = label_
        return label_

    def final_names(self) -> dict:
        """Fold tiny crumbs into the closest voice and resolve enrolled voices."""
        if not self.centroids:
            return {}
        prefix = self._prefix()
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

        # Match primary centroids against single enrolled user voice profile (legacy path)
        enrolled_target = None
        if not self.enrolled_profiles and self.enrolled_emb is not None and len(self.enrolled_emb) > 0 and unit:
            enr_norm = self.enrolled_emb / np.linalg.norm(self.enrolled_emb)
            if len(enr_norm) == len(unit[0]):
                sims = [float(np.dot(unit[b], enr_norm)) for b in order]
                if sims and max(sims) >= self.threshold:
                    enrolled_target = order[int(np.argmax(sims))]

        mapping = {}
        for i in range(len(talk)):
            tgt = target[i]
            if enrolled_target is not None and tgt == enrolled_target:
                mapping[f"{prefix}{i + 1}"] = self.enrolled_name or "Me"
            else:
                mapping[f"{prefix}{i + 1}"] = f"{prefix}{order.index(tgt) + 1}"
        return mapping


def whisper_vocabulary(model_dir: str) -> frozenset:
    """Common English words: Whisper's whole-word tokens (about 24,500). Used to tell real English inside a Nepali
    sentence from Whisper's English-looking guesses at Nepali words."""
    import json
    import re
    from pathlib import Path

    try:
        vocab = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    except Exception:
        return frozenset()
    return frozenset(t[1:].lower() for t in vocab if t.startswith("Ġ") and re.fullmatch(r"[A-Za-z]{2,}", t[1:]))


class WhisperEnglish:
    """Whisper as the English side of Mixed routing when Apple speech isn't available (run from source).
    Same call as Apple's engine: word probabilities go into `confidences`."""

    def __init__(self, model_dir: str):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_dir, device="cpu", compute_type="int8")
        self.vocabulary = whisper_vocabulary(model_dir)
        self.hotwords: Optional[str] = None  # the custom glossary, so Whisper hears those names and terms

    supports_word_times = True  # Mixed puts its English words back inside Nepali sentences

    def transcribe(self, audio: np.ndarray, language: str = "en", confidences: Optional[list] = None,
                   words_out: Optional[list] = None, **_) -> str:
        words = self._words(audio)
        if confidences is not None:
            confidences.extend(w.probability for w in words)
        if words_out is not None:
            words_out.extend((w.word.strip(), float(w.start), float(w.end), float(w.probability)) for w in words)
        return "".join(w.word for w in words).strip()

    def _words(self, audio: np.ndarray) -> list:
        # Capped at far more than anyone says: on Nepali speech Whisper can loop ("Please, please, ...") for hundreds
        # of words, which also stalls the live transcript. (Whisper allows 448 tokens per window in all.)
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1, word_timestamps=True,
                                            condition_on_previous_text=False, temperature=0.0,
                                            max_new_tokens=min(400, int(len(audio) / 16000 * 8) + 16),
                                            hotwords=self.hotwords or None)
        return [w for s in segments for w in (s.words or [])]


class _GrowAudioBuffer:
    """Amortized-O(N) 1-D float32 audio buffer returning zero-copy slice views."""

    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._len = 0

    @property
    def total_samples(self) -> int:
        return self._len

    def append(self, samples: np.ndarray) -> None:
        n = len(samples)
        if n == 0:
            return
        needed = self._len + n
        if needed > len(self._buf):
            new_cap = max(needed, max(SAMPLE_RATE * 16, len(self._buf) * 2))
            grown = np.empty(new_cap, dtype=np.float32)
            if self._len > 0:
                grown[: self._len] = self._buf[: self._len]
            self._buf = grown
        self._buf[self._len : needed] = samples
        self._len = needed

    def view(self) -> np.ndarray:
        return self._buf[: self._len]

    def clear(self) -> None:
        self._len = 0


class _SpeakerStream:
    """Buffers chunks for one pre-labeled speaker (e.g., a Teams bot track) or unlabeled stream."""

    def __init__(self, process_fn, base_start: float = 0.0):
        self._process_fn = process_fn
        self.base_start = base_start
        self._buf = _GrowAudioBuffer()
        self.pieces = EarlyPieces(process_fn, max_piece_sec=MIXED_PIECE_SEC)
        self.completed: list = []

    @property
    def total_samples(self) -> int:
        return self._buf.total_samples

    def append(self, chunk: AudioChunk, update: bool = True) -> None:
        samples = np.asarray(chunk.samples, dtype=np.float32)
        if len(samples) == 0:
            return
        if self.total_samples == 0 and not self.completed:
            self.base_start = float(chunk.start)
        else:
            expected = self.base_start + self.total_samples / SAMPLE_RATE
            gap = float(chunk.start) - expected
            if gap > 2.0:
                self._flush_current()
                self.base_start = float(chunk.start)
            elif gap > 0.02:
                pad = np.zeros(int(round(gap * SAMPLE_RATE)), dtype=np.float32)
                self._buf.append(pad)
        self._buf.append(samples)
        if update:
            self.pieces.update(self._audio())

    def _audio(self) -> np.ndarray:
        return self._buf.view()

    def _flush_current(self) -> None:
        if self.total_samples > 0:
            offset = int(round(self.base_start * SAMPLE_RATE))
            for s, e, res in self.pieces.finish(self._audio()):
                self.completed.append((offset + s, offset + e, res))
        self._buf.clear()
        self.pieces = EarlyPieces(self._process_fn, max_piece_sec=MIXED_PIECE_SEC)

    def results(self) -> list:
        offset = int(round(self.base_start * SAMPLE_RATE))
        cur = [(offset + s, offset + e, res) for s, e, res in self.pieces.results()]
        return self.completed + cur

    def finish(self) -> list:
        self._flush_current()
        return list(self.completed)


class LiveTranscriber:
    """Feed it 16 kHz float32 audio or AudioChunks as often as you like; read lines()."""

    def __init__(self, kriti=None, english=None, speakers: Optional[Speakers] = None, language: str = "mixed"):
        if language not in ("mixed", "ne", "en"):
            raise ValueError(language)
        if language in ("mixed", "ne") and kriti is None:
            raise ValueError("Nepali needs Kriti")
        if language == "en" and english is None:
            raise ValueError("English needs Apple speech or Whisper")
        self.kriti, self.english, self.speakers, self.language = kriti, english, speakers, language
        self.mixed = MixedTranscriber(english, kriti) if english is not None and kriti is not None else None
        self.pieces = EarlyPieces(self._split_piece, max_piece_sec=MIXED_PIECE_SEC)
        self._unlabeled_buf = _GrowAudioBuffer()
        self._labeled_streams: Dict[str, _SpeakerStream] = {}
        self._source_seen = 0
        self._lock = threading.Lock()

    def _split_piece(self, piece: np.ndarray) -> List[tuple]:
        """Split a stretch at CAM++ speaker-change boundaries even without pauses."""
        rec = self.speakers.recognizer if self.speakers is not None else None
        spans = detect_speaker_changes(piece, rec) if rec is not None else [(0, len(piece))]
        out = []
        for s, e in spans:
            sub = piece[s:e]
            if not len(sub) or float(np.max(np.abs(sub))) < 0.002:
                continue
            out.append((s, e, self._piece(sub)))
        return out

    def _piece(self, piece: np.ndarray, speaker_override: Optional[str] = None) -> tuple:
        """(english, confidence, devanagari, speaker) for one stretch."""
        if not len(piece) or float(np.max(np.abs(piece))) < 0.002:
            return "", 0.0, "", ""
        if speaker_override:
            speaker = speaker_override
        else:
            speaker = self.speakers.assign(piece) if self.speakers is not None else "S1"
        if self.language == "en":
            return (self.english.transcribe(piece, language="en", confidences=[]) or "").strip(), 1.0, "", speaker
        if self.language == "ne" or self.mixed is None:
            return "", 0.0, (self.kriti.transcribe(piece, language="ne") or "").strip(), speaker
        english, confidence, devanagari, merged = self.mixed.piece(piece)
        return english, confidence, devanagari, speaker, merged

    def _ingest_chunks(self, chunks: Sequence[AudioChunk], update: bool = True) -> None:
        unlabeled_added = False
        for chunk in chunks:
            if chunk.speaker:
                spk = chunk.speaker
                stream = self._labeled_streams.get(spk)
                if stream is None:
                    stream = _SpeakerStream(lambda p, s=spk: self._piece(p, speaker_override=s), base_start=float(chunk.start))
                    self._labeled_streams[spk] = stream
                stream.append(chunk, update=update)
            else:
                samples = np.asarray(chunk.samples, dtype=np.float32)
                if len(samples) > 0:
                    self._unlabeled_buf.append(samples)
                    unlabeled_added = True
        if update and unlabeled_added:
            self.pieces.update(self._unlabeled_buf.view())

    def feed(self, audio: np.ndarray) -> None:
        with self._lock:
            self.pieces.update(audio)

    def feed_chunk(self, chunk: AudioChunk) -> None:
        self.feed_chunks([chunk])

    def feed_chunks(self, chunks: Sequence[AudioChunk]) -> None:
        with self._lock:
            self._ingest_chunks(chunks, update=True)

    def feed_source(self, source: AudioSource) -> None:
        if getattr(source, "is_mixed_stream", False):
            self.feed(source.audio())
            return
        all_chunks = source.chunks()
        with self._lock:
            new_chunks = all_chunks[self._source_seen :]
            self._source_seen = len(all_chunks)
            if new_chunks:
                self._ingest_chunks(new_chunks, update=True)

    def _finalize_lines(self, raw_unlabeled: list, labeled_results: list) -> List[Line]:
        names = self.speakers.final_names() if self.speakers is not None else {}
        unlabeled_lines = self._lines(raw_unlabeled)
        for line in unlabeled_lines:
            line.speaker = names.get(line.speaker, line.speaker)
        labeled_lines = self._lines(labeled_results)
        combined = unlabeled_lines + labeled_lines
        combined.sort(key=lambda l: (l.start, l.end))
        return combined

    def finish(self, audio: np.ndarray) -> List[Line]:
        """All lines, with small speaker groups folded into the closest voice."""
        with self._lock:
            raw_unlabeled = self.pieces.finish(audio)
            labeled_results = [r for s in self._labeled_streams.values() for r in s.finish()]
        return self._finalize_lines(raw_unlabeled, labeled_results)

    def finish_chunks(self, chunks: Sequence[AudioChunk] = ()) -> List[Line]:
        """Finalize transcription for incrementally pushed AudioChunks."""
        with self._lock:
            if chunks:
                self._ingest_chunks(chunks, update=False)
            unlabeled_audio = self._unlabeled_buf.view()
            raw_unlabeled = self.pieces.finish(unlabeled_audio) if len(unlabeled_audio) > 0 else self.pieces.results()
            labeled_results = [r for s in self._labeled_streams.values() for r in s.finish()]
        return self._finalize_lines(raw_unlabeled, labeled_results)

    def finish_source(self, source: AudioSource) -> List[Line]:
        """Finalize transcription from an AudioSource (reads any remaining chunks)."""
        if getattr(source, "is_mixed_stream", False):
            return self.finish(source.audio())
        all_chunks = source.chunks()
        with self._lock:
            new_chunks = all_chunks[self._source_seen :]
            self._source_seen = len(all_chunks)
            if new_chunks:
                self._ingest_chunks(new_chunks, update=False)
            if not self._labeled_streams:
                audio = source.audio()
                raw_unlabeled = self.pieces.finish(audio)
                labeled_results = []
            else:
                unlabeled_audio = self._unlabeled_buf.view()
                raw_unlabeled = self.pieces.finish(unlabeled_audio) if len(unlabeled_audio) > 0 else self.pieces.results()
                labeled_results = [r for s in self._labeled_streams.values() for r in s.finish()]
        return self._finalize_lines(raw_unlabeled, labeled_results)

    def lines(self) -> List[Line]:
        with self._lock:
            unlabeled = self._lines(self.pieces.results())
            labeled = self._lines([r for s in self._labeled_streams.values() for r in s.results()])
        combined = unlabeled + labeled
        combined.sort(key=lambda l: (l.start, l.end))
        return combined

    def _lines(self, results: list) -> List[Line]:
        flat = []
        for start, end, payload in results:
            if isinstance(payload, list):
                for sub_s, sub_e, item in payload:
                    flat.append((start + sub_s, start + sub_e, item))
            else:
                flat.append((start, end, payload))
        out = []
        for start, end, (english, confidence, devanagari, speaker, *merged) in flat:
            if self.language == "en":
                text, lang = english, "en"
            elif self.language == "ne" or self.mixed is None:
                text, lang = devanagari, "ne"
            else:
                seg = MixedTranscriber.timed_segments([(start, end, (english, confidence, devanagari, *merged))])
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

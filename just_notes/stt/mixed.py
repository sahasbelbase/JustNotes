"""Mixed Nepali + English, copied from Just Talk's Mixed mode (MIXED_* in just_talk/app/main.py).

People who mix Nepali and English switch language mid-sentence, so the recording is cut at
pauses into stretches of at most MIXED_PIECE_SEC. Apple and Kriti both transcribe each stretch:
Apple's English is used where Apple was sure and heard the same sounds as Kriti, Kriti's
Devanagari everywhere else. Finished stretches can be recognized while the recording goes on.
"""

from __future__ import annotations

import sys
import time
from typing import Callable, Optional

import numpy as np

from ..text.filters import light_local_cleanup
from ..text.scoring import language_words, sound_overlap
from .long_form import EarlyPieces

# Use Apple's English only when it was sure and heard the same sounds Kriti did. Logged on every
# mixed recording so these can be tuned from real speech.
MIXED_APPLE_MIN_CONFIDENCE = 0.6
MIXED_MIN_SOUND_OVERLAP = 0.55
MIXED_APPLE_SURE = 0.9  # Nepali stretches stay below about 0.55 Apple confidence
# Kriti itself wrote English ("द", "एन्ड", "इज") and no Nepali grammar words: it was English, even when
# Apple was unsure (0.5-0.6 on a long English story, whose stretches then came out as Devanagari).
MIXED_KRITI_ENGLISH_WORDS = 0.1
MIXED_APPLE_MIN_IF_KRITI_ENGLISH = 0.4
MIXED_PIECE_SEC = 8.0  # language is decided per stretch of this length at most, cut at pauses
# The on-device model drops whole sentences from long Nepali (it trained on up to ~80 words), so
# it translates a few stretches at a time, which scores much better on long speech.
MIXED_TRANSLATE_MAX_WORDS = 40

SAMPLE_RATE = 16000


class MixedTranscriber:
    """Apple + Kriti per stretch of speech. `apple.transcribe(audio, language="en", confidences=[])`
    fills in Apple's word confidences; `kriti.transcribe(audio, language="ne")` gives Devanagari."""

    def __init__(self, apple, kriti, noise_filter=None) -> None:
        self.apple = apple
        self.kriti = kriti
        self.noise_filter = noise_filter

    def early_pieces(self) -> EarlyPieces:
        """Stretches recognized while the recording goes on; pass it back to transcribe()."""
        return EarlyPieces(self.piece, max_piece_sec=MIXED_PIECE_SEC)

    def piece(self, piece) -> tuple:
        """(Apple's English, Apple's average word confidence, Kriti's Devanagari) for one stretch."""
        if not len(piece) or float(np.max(np.abs(piece))) < 0.002:  # a thinking pause
            return "", 0.0, ""
        if self.noise_filter is not None:
            piece = self.noise_filter.filter(piece, sr=SAMPLE_RATE)
        confs: list = []
        english = (self.apple.transcribe(piece, language="en", confidences=confs) or "").strip()
        devanagari = (self.kriti.transcribe(piece, language="ne") or "").strip()
        return english, sum(confs) / len(confs) if confs else 0.0, devanagari

    @staticmethod
    def timed_segments(results: list, log: bool = False) -> list:
        """[(start, end, text, "en" | "ne")] from recognized stretches (start and end in samples):
        Apple's English where Apple was confident and heard the same sounds as Kriti, Kriti's
        Devanagari everywhere else."""
        segments = []
        for start, end, (english, confidence, devanagari) in results:
            if not english and not devanagari:
                continue
            overlap = sound_overlap(english, devanagari)
            en_words, ne_words = language_words(devanagari)
            use_english = bool(english) and (
                (confidence >= MIXED_APPLE_MIN_CONFIDENCE and overlap >= MIXED_MIN_SOUND_OVERLAP)
                or confidence >= MIXED_APPLE_SURE
                or (en_words >= MIXED_KRITI_ENGLISH_WORDS and ne_words == 0 and confidence >= MIXED_APPLE_MIN_IF_KRITI_ENGLISH)
            )
            if log:
                print(f"[STT] Mixed {(end - start) / SAMPLE_RATE:.1f}s -> {'EN' if use_english else 'NE'} "
                      f"(Apple confidence {confidence:.2f}, sound overlap {overlap:.2f}, Kriti English/Nepali words "
                      f"{en_words:.2f}/{ne_words:.2f}) Apple={english!r} Kriti={devanagari!r}", file=sys.stderr)
            text = english if use_english else devanagari
            if text:
                segments.append((start, end, text, "en" if use_english else "ne"))
        return segments

    @classmethod
    def segments_from(cls, results: list, log: bool = False) -> list:
        """[(text, "en" | "ne")], as timed_segments() without the times."""
        return [(text, lang) for _, _, text, lang in cls.timed_segments(results, log)]

    def transcribe(self, audio, early: Optional[EarlyPieces] = None, timed: bool = False) -> list:
        """Segments for the whole recording. `early` has the stretches already recognized while
        it was going on, so only the rest is done now."""
        started = time.monotonic()
        pieces = early if early is not None else self.early_pieces()
        done_early = len(pieces)
        results = pieces.finish(audio)
        segments = self.timed_segments(results, log=True)
        print(f"[STT] Mixed: {done_early} of {len(results)} stretches done early, "
              f"rest took {time.monotonic() - started:.2f}s", file=sys.stderr)
        return segments if timed else [(text, lang) for _, _, text, lang in segments]

    def preview(self, pieces: EarlyPieces, audio, live: Callable) -> str:
        """Live text: finished stretches as they will be shown (Apple's English where it heard
        English, Kriti's Devanagari elsewhere), then `live`'s guess for the stretch still going."""
        done = pieces.results()
        tail = audio[done[-1][1]:] if done else audio
        shown = " ".join(text for text, _ in self.segments_from(done))
        current = live(tail) if len(tail) >= int(SAMPLE_RATE * 0.35) else ""
        return f"{shown} {current or ''}".strip()


def segment_runs(segments: list, max_words: int = MIXED_TRANSLATE_MAX_WORDS) -> list:
    """[(lang, text)]: consecutive same-language stretches joined, up to max_words per run."""
    runs: list = []
    for text, seg_lang in segments:
        if runs and runs[-1][0] == seg_lang and len(runs[-1][1].split()) + len(text.split()) <= max_words:
            runs[-1] = (seg_lang, f"{runs[-1][1]} {text}")
        else:
            runs.append((seg_lang, text))
    return runs


def translate_segments(run_local: Callable, segments: list, done: Optional[dict] = None):
    """Translate the Nepali stretches and clean up the English ones, a few same-language stretches
    per call: whole sentences for context, short enough that the model keeps every detail.
    `run_local(lang, text)` returns (result, ok, message). `done` has runs already translated."""
    runs, parts, failed, msg = segment_runs(segments), [], 0, ""
    for run in runs:
        result, ok, msg = (done or {}).get(run) or (None, False, "")
        if not ok:
            result, ok, msg = run_local(*run)
        if not ok:
            # Keep the rest polished: one rejected run used to send a whole 100-word story out raw
            failed += 1
            print(f"[LocalAI] {run[0]} run kept as heard ({msg}): {run[1][:60]!r}", file=sys.stderr)
            result = light_local_cleanup(run[1])
        parts.append(result)
    if runs and failed == len(runs):
        return "", False, msg
    return " ".join(parts), True, ""

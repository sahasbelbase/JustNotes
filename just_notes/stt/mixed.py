"""Mixed Nepali + English, copied from Just Talk's Mixed mode (MIXED_* in just_talk/app/main.py).

People who mix Nepali and English switch language mid-sentence, so the recording is cut at
pauses into stretches of at most MIXED_PIECE_SEC. Apple and Kriti both transcribe each stretch:
Apple's English is used where Apple was sure and heard the same sounds as Kriti, Kriti's
Devanagari everywhere else. Finished stretches can be recognized while the recording goes on.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from collections import Counter
from typing import Callable, Optional

import numpy as np

from ..text.filters import light_local_cleanup
from ..text.scoring import _NEPALI_SUFFIXES, _NEPALI_WORDS, language_words, sound_overlap, strip_word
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
# English nobody could have said: one word filling most of the stretch, or faster than anyone talks. Whisper
# does this on Nepali speech ("Please, please, please, ..." x150 on a simulated meeting) and is confident about it.
LOOP_MIN_WORDS = 6
LOOP_TOP_WORD_SHARE = 0.5
MAX_WORDS_PER_SEC = 8.0  # people peak around 5-6 words a second


# English words inside a Nepali sentence ("client ले Nepali support माग्नुभएको छ"): the stretch goes to Kriti, which
# can only spell them in Devanagari, often wrongly (खलयनले). Where Whisper heard an English word at the same moment
# that sounds like what Kriti wrote, Whisper's spelling is used. Nepali grammar words are never replaced, and a
# Nepali ending stays: डास्टबर्डको -> "dashboard को".
# Sounding alike is not enough: Whisper also "hears" Nepali words as English-looking ones (दिन्छु -> "Dintu",
# अलि -> "Ali"), which by construction sound like Kriti's word. So the English must be a real, common English word
# (Whisper's own vocabulary), and short words, which collide with Nepali most often, need more certainty.
# Tuned on the simulated meetings (lab/simulate): mixed meeting character error 31% -> 27% (clean) and 37% -> 34%
# (room); the Nepali-only and English-only meetings unchanged within one word.
MERGE_MIN_PROB = 0.7  # Whisper's own probability for the word
MERGE_MIN_SOUND = 0.5  # sound_overlap between the English word(s) and Kriti's word(s) at that time
MERGE_SHORT_LETTERS = 5  # a word this short or shorter ...
MERGE_SHORT_MIN_PROB = 0.9  # ... needs this probability
MERGE_SLACK_SEC = 0.12  # the two engines' word times differ a little


def _split_ending(word: str) -> tuple:
    for suffix in sorted(_NEPALI_SUFFIXES, key=len, reverse=True):
        if len(word) > len(suffix) + 1 and word.endswith(suffix):
            return word[: -len(suffix)], suffix
    return word, ""


def merge_english_words(kriti_text: str, kriti_words: list, english_words: list, vocabulary=None) -> str:
    """Kriti's Devanagari with the English words Whisper heard put back. kriti_words: [(word, start, end)],
    english_words: [(word, start, end, probability)], times in seconds from the start of the stretch.
    vocabulary: lowercase English words allowed back in (no vocabulary: nothing is merged)."""
    if not kriti_words or not english_words or not vocabulary:
        return kriti_text

    def overlap(a0, a1, b0, b1):
        return min(a1, b1) - max(a0, b0)

    # Each Kriti word belongs to the English word it overlaps most (any English word, kept or not), so a
    # replacement only takes the Kriti words its own English accounts for.
    owner = []
    for _, ks, ke in kriti_words:
        best = max(range(len(english_words)), key=lambda j: overlap(ks, ke, english_words[j][1], english_words[j][2]))
        owner.append(best if overlap(ks, ke, english_words[best][1], english_words[best][2]) > -MERGE_SLACK_SEC else None)
    keep = []
    for j, (word, start, end, prob) in enumerate(english_words):
        clean = word.strip(".,!?;:\"'()")
        ok = (re.fullmatch(r"[A-Za-z][A-Za-z']*", clean) and (clean.lower() in vocabulary or clean.lower() in ("i", "a"))
              and prob >= (MERGE_SHORT_MIN_PROB if len(clean) <= MERGE_SHORT_LETTERS else MERGE_MIN_PROB))
        keep.append(clean if ok else None)
    groups: list = []  # [(english words, {kriti indexes})]: runs of kept English words, with the Kriti words they own
    for j, clean in enumerate(keep):
        hits = {i for i, o in enumerate(owner) if o == j}
        if clean is None:
            groups.append(None)  # a dropped English word ends a run
            continue
        if groups and groups[-1] is not None and (not hits or not groups[-1][1] or max(groups[-1][1]) + 1 >= min(hits)):
            groups[-1][0].append(clean)
            groups[-1][1].update(hits)
        else:
            groups.append(([clean], set(hits)))
    groups = [g for g in groups if g is not None and g[1]]
    out = [w for w, _, _ in kriti_words]
    taken: set = set()
    for english, hits in groups:
        lo, hi = min(hits), max(hits)
        span = range(lo, hi + 1)
        if taken & set(span) or len(hits) != len(span):
            continue
        stem, ending = _split_ending(out[hi])
        kriti = [strip_word(w) for w in out[lo:hi]] + [strip_word(stem)]
        if any(w in _NEPALI_WORDS for w in kriti):
            continue
        phrase = " ".join(english)
        if sound_overlap(phrase, " ".join(kriti)) < MERGE_MIN_SOUND:
            continue
        out[lo] = phrase + (f" {ending}" if ending else "")
        for i in span:
            if i != lo:
                out[i] = ""
        taken.update(span)
    merged = " ".join(w for w in out if w)
    return merged + "।" if kriti_text.endswith("।") and not merged.endswith("।") else merged


def looks_invented(english: str, seconds: float) -> bool:
    words = re.findall(r"[a-z0-9']+", english.lower())
    if len(words) >= LOOP_MIN_WORDS and Counter(words).most_common(1)[0][1] / len(words) > LOOP_TOP_WORD_SHARE:
        return True
    return seconds > 0 and len(words) > MAX_WORDS_PER_SEC * seconds + 4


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
        """(Apple's English, Apple's average word confidence, Kriti's Devanagari, Kriti's Devanagari with the English
        words put back) for one stretch. The last is Kriti's text unchanged when the English engine has no word times."""
        if not len(piece) or float(np.max(np.abs(piece))) < 0.002:  # a thinking pause
            return "", 0.0, "", ""
        if self.noise_filter is not None:
            piece = self.noise_filter.filter(piece, sr=SAMPLE_RATE)
        confs: list = []
        timed = getattr(self.apple, "supports_word_times", False) and hasattr(self.kriti, "transcribe_timed")
        # Both engines at once (ONNX Runtime and Whisper's CTranslate2 release the GIL): about half the wait per stretch
        kriti_out: list = []

        def run_kriti():
            kriti_out.append(self.kriti.transcribe_timed(piece) if timed else (self.kriti.transcribe(piece, language="ne"), []))

        worker = threading.Thread(target=run_kriti, daemon=True)
        worker.start()
        en_words: list = []
        try:
            if timed:
                english = self.apple.transcribe(piece, language="en", confidences=confs, words_out=en_words)
            else:
                english = self.apple.transcribe(piece, language="en", confidences=confs)
            english = (english or "").strip()
        finally:
            worker.join()
        devanagari, kriti_words = kriti_out[0] if kriti_out else ("", [])
        devanagari = (devanagari or "").strip()
        merged = (merge_english_words(devanagari, kriti_words, en_words, getattr(self.apple, "vocabulary", None))
                  if timed else devanagari)
        return english, sum(confs) / len(confs) if confs else 0.0, devanagari, merged

    @staticmethod
    def timed_segments(results: list, log: bool = False) -> list:
        """[(start, end, text, "en" | "ne")] from recognized stretches (start and end in samples):
        Apple's English where Apple was confident and heard the same sounds as Kriti, Kriti's
        Devanagari everywhere else."""
        segments = []
        for start, end, payload in results:
            english, confidence, devanagari = payload[:3]
            merged = payload[3] if len(payload) > 3 and payload[3] else devanagari
            if not english and not devanagari:
                continue
            if english and looks_invented(english, (end - start) / SAMPLE_RATE):
                english, confidence = "", 0.0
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
            text = english if use_english else merged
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

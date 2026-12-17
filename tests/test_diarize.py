"""Tests for VAD, CAM++ speaker change detection (no pause required), and overlap handling."""

import numpy as np

from just_notes.audio.diarize import (
    OVERLAPPING_LABEL,
    SAMPLE_RATE,
    detect_speaker_changes,
    diarize_audio,
    is_overlapping_speech,
    vad_speech_spans,
)
from just_notes.live import LiveTranscriber, Speakers


class _MixedVoiceRecognizer:
    """Synthetic CAM++ recognizer: embedding is unit vector along dim `val`, or equal blend when val == 9."""

    def extract_embedding(self, audio):
        mean_val = float(np.mean(audio))
        e = np.zeros(8, dtype=np.float32)
        if abs(mean_val - 0.9) < 0.05:
            # Simultaneous blend of speaker 1 and speaker 2
            e[1] = 1.0 / np.sqrt(2.0)
            e[2] = 1.0 / np.sqrt(2.0)
            return e
        idx = int(round(mean_val * 10)) % 8
        e[idx] = 1.0
        return e


def test_vad_finds_speech_spans_and_drops_silence():
    silence = np.zeros(int(1.0 * SAMPLE_RATE), dtype=np.float32)
    speech1 = np.full(int(1.5 * SAMPLE_RATE), 0.1, dtype=np.float32)
    speech2 = np.full(int(1.5 * SAMPLE_RATE), 0.15, dtype=np.float32)
    audio = np.concatenate([silence, speech1, silence, speech2, silence])

    spans = vad_speech_spans(audio)
    assert len(spans) == 2
    assert spans[0][0] >= int(0.8 * SAMPLE_RATE) and spans[0][1] <= int(2.7 * SAMPLE_RATE)
    assert spans[1][0] >= int(3.3 * SAMPLE_RATE)


def test_speaker_change_detection_splits_without_pause():
    rec = _MixedVoiceRecognizer()
    # 2.5s of speaker 1 immediately followed by 2.5s of speaker 2 (ZERO silence gap)
    s1 = np.full(int(2.5 * SAMPLE_RATE), 0.1, dtype=np.float32)
    s2 = np.full(int(2.5 * SAMPLE_RATE), 0.2, dtype=np.float32)
    continuous = np.concatenate([s1, s2])

    spans = detect_speaker_changes(continuous, rec)
    assert len(spans) == 2
    cut = spans[0][1] / SAMPLE_RATE
    assert 1.8 <= cut <= 3.2


def test_overlap_detection_marks_overlapping_speech():
    rec = _MixedVoiceRecognizer()
    v1 = np.zeros(8, dtype=np.float32)
    v1[1] = 1.0
    v2 = np.zeros(8, dtype=np.float32)
    v2[2] = 1.0
    enrolled = {"Alice": v1, "Bob": v2}

    overlap_seg = np.full(int(2.0 * SAMPLE_RATE), 0.9, dtype=np.float32)
    assert is_overlapping_speech(overlap_seg, rec, enrolled_profiles=enrolled) is True

    segs = diarize_audio(
        np.concatenate([
            np.full(int(2.0 * SAMPLE_RATE), 0.1, dtype=np.float32),
            np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32),
            overlap_seg,
        ]),
        rec,
        enrolled_profiles=enrolled,
    )
    assert [s.speaker for s in segs] == ["Alice", OVERLAPPING_LABEL]
    assert segs[1].overlapping is True


def test_live_transcriber_splits_continuous_speaker_change_without_pause():
    class StubEnglish:
        def transcribe(self, audio, language="en", confidences=None):
            if confidences is not None:
                confidences.extend([0.95, 0.95])
            return "first person" if float(np.mean(audio)) < 0.15 else "second person"

    rec = _MixedVoiceRecognizer()
    v1 = np.zeros(8, dtype=np.float32)
    v1[1] = 1.0
    v2 = np.zeros(8, dtype=np.float32)
    v2[2] = 1.0

    live = LiveTranscriber(
        english=StubEnglish(),
        speakers=Speakers(rec, enrolled_profiles={"Alice": v1, "Bob": v2}),
        language="en",
    )
    continuous = np.concatenate([
        np.full(int(2.5 * SAMPLE_RATE), 0.1, dtype=np.float32),
        np.full(int(2.5 * SAMPLE_RATE), 0.2, dtype=np.float32),
    ])
    lines = live.finish(continuous)
    assert [(l.speaker, l.text) for l in lines] == [
        ("Alice", "first person"),
        ("Bob", "second person"),
    ]

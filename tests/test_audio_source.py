"""Tests for the AudioSource interface and per-speaker chunk routing in LiveTranscriber."""

import numpy as np

from just_notes.audio.call_recorder import SystemAudioSource
from just_notes.audio.source import SAMPLE_RATE, AudioChunk, AudioSource
from just_notes.live import LiveTranscriber, Speakers
from just_notes.recorder import MicRecorder, MicSource


class _StubEnglish:
    def __init__(self, text_fn=None):
        self.text_fn = text_fn or (lambda audio: "hello team")

    def transcribe(self, audio, language="en", confidences=None):
        if confidences is not None:
            confidences.extend([0.95, 0.95])
        return self.text_fn(audio)


class _StubKriti:
    def transcribe(self, audio, language=None):
        return "नमस्ते"


class _FailIfCalledVoices:
    def extract_embedding(self, piece):
        raise AssertionError("CAM++ should not run on pre-labeled speaker chunks")


def test_builtin_sources_implement_audio_source_protocol():
    assert isinstance(MicSource(), AudioSource)
    assert isinstance(SystemAudioSource(), AudioSource)
    assert isinstance(MicRecorder(), AudioSource)


def test_mic_source_emits_timestamped_chunks_with_optional_speaker():
    mic = MicSource(speaker="Me")
    block = np.full((1600, 1), 0.1, np.float32)
    mic._callback(block, 1600, None, None)
    mic._callback(block, 1600, None, None)

    chunks = mic.chunks()
    assert len(chunks) == 2
    assert chunks[0].start == 0.0 and chunks[0].speaker == "Me"
    assert abs(chunks[1].start - 0.1) < 1e-6 and chunks[1].speaker == "Me"
    assert len(mic.audio()) == 3200


def test_labeled_chunks_keep_speakers_separate_and_skip_diarizer():
    speech = np.full(int(2.0 * SAMPLE_RATE), 0.1, np.float32)
    # Use signal amplitude to distinguish what each speaker said
    alice_audio = speech * 1.0
    bob_audio = speech * 2.0

    def eng(audio):
        return "from alice" if float(np.mean(np.abs(audio))) < 0.15 else "from bob"

    live = LiveTranscriber(
        kriti=_StubKriti(),
        english=_StubEnglish(eng),
        speakers=Speakers(_FailIfCalledVoices()),
        language="en",
    )
    live.feed_chunks([
        AudioChunk(samples=alice_audio, start=0.0, speaker="Alice"),
        AudioChunk(samples=bob_audio, start=3.0, speaker="Bob"),
        AudioChunk(samples=alice_audio, start=6.0, speaker="Alice"),
    ])
    lines = live.finish_chunks()
    assert [(l.speaker, l.text) for l in lines] == [
        ("Alice", "from alice"),
        ("Bob", "from bob"),
        ("Alice", "from alice"),
    ]
    assert lines[1].start >= 3.0 and lines[2].start >= 6.0


def test_feed_source_works_with_custom_source():
    class BotSource:
        def __init__(self):
            self.paused = False
            self.level_db = -20.0
            self._chunks = [
                AudioChunk(samples=np.full(SAMPLE_RATE * 2, 0.1, np.float32), start=0.0, speaker="Sita"),
                AudioChunk(samples=np.full(SAMPLE_RATE * 2, 0.1, np.float32), start=4.0, speaker="Ram"),
            ]

        def start(self): pass
        def stop(self): return self.audio()
        def audio(self): return np.concatenate([c.samples for c in self._chunks])
        def seconds(self): return 4.0
        def chunks(self): return list(self._chunks)

    src = BotSource()
    assert isinstance(src, AudioSource)
    live = LiveTranscriber(kriti=_StubKriti(), english=_StubEnglish(), language="en")
    live.feed_source(src)
    lines = live.finish_source(src)
    assert [l.speaker for l in lines] == ["Sita", "Ram"]

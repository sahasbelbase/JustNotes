"""Turning kept takes into voice training clips: trimming, clicks, long pauses and false starts."""

import numpy as np

from lab.recorder import server as recorder
from lab.voice import build_set as bs

SR = 48000


def _take(parts, secs, noise=0.0003):
    """Silence with tones ("speech") and clicks at given (start, end) seconds."""
    rng = np.random.default_rng(0)
    audio = rng.normal(0, noise, int(secs * SR)).astype(np.float32)
    for start, end in parts:
        t = np.arange(int((end - start) * SR)) / SR
        audio[int(start * SR):int(start * SR) + len(t)] += (0.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    return audio


def test_clicks_are_left_out_and_long_pauses_shortened():
    # Space pressed at 0.3 s (a 20 ms click), words at 0.8-2.0 and 3.5-4.5 (a 1.5 s pause), Space at 5.0 s
    audio = _take([(0.3, 0.32), (0.8, 2.0), (3.5, 4.5), (5.0, 5.02)], 5.6)
    ranges = bs.cut_points(audio, SR)
    assert len(ranges) == 2
    assert 0.6 <= ranges[0][0] / SR <= 0.7  # 0.15 s before the first word, after the click
    assert ranges[-1][1] / SR <= 4.8  # 0.25 s after the last word, before the stop click
    clip = bs.joined(audio, SR, ranges)
    assert abs(len(clip) / SR - (0.15 + 1.2 + 0.4 + 1.0 + 0.25)) < 0.08  # the pause is now 0.4 s


def test_sound_before_space_is_not_part_of_the_reading():
    audio = _take([(0.0, 0.25), (1.0, 2.5)], 3.2)  # something heard before Space, then the sentence
    assert len(bs.phrases(audio, SR)[0]) == 1


def test_a_false_start_is_dropped_only_when_the_rest_is_the_whole_sentence(monkeypatch):
    audio = _take([(0.6, 1.2), (3.2, 5.0)], 5.6)  # a false start, a 2 s pause, the reading
    row = {"id": "ne-004", "lang": "ne", "text": "तपाईंले पठाउनुभएको फाइल खोलेको छैन"}
    monkeypatch.setattr(recorder, "_engines", {"kriti": object()})
    heard_whole = "तिमीले पठाउनु तपाईंले पठाउनुभएको फाइल खोलेको छैन"
    monkeypatch.setattr(recorder, "heard", lambda clip, sr, lang: heard_whole if len(clip) / sr > 2.5 else row["text"])
    assert bs.drop_false_start(audio, SR, row, row["text"]) == 1
    # The recognizer missed a real first word: dropping it scores the same, so it stays
    monkeypatch.setattr(recorder, "heard", lambda clip, sr, lang: "पठाउनुभएको फाइल खोलेको छैन")
    assert bs.drop_false_start(audio, SR, row, row["text"]) == 0
    # What follows the pause is only half the sentence: never dropped, whatever the first part scored
    monkeypatch.setattr(recorder, "heard", lambda clip, sr, lang: "x y z w q" if len(clip) / sr > 2.5 else "खोलेको छैन")
    assert bs.drop_false_start(audio, SR, row, row["text"]) == 0

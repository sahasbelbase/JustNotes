"""Blind listening test: hidden names, same loudness, ratings saved."""

import io
import json
import wave

import numpy as np

from lab.recorder.server import save_wav
from lab.tts import listen


def _lab(tmp_path, monkeypatch, rnd="ft1"):
    monkeypatch.setenv("JUSTNOTES_LAB", str(tmp_path))
    data = tmp_path / "voice" / "step1" / "dataset"
    (data / "wavs").mkdir(parents=True)
    rows = []
    for i, item in enumerate(listen.ITEMS):
        rows.append({"id": item, "lang": "ne", "text": f"sentence {i}"})
        for k, system in enumerate(listen.ROUNDS[rnd]["systems"]):
            folder = data / "wavs" if system == "real" else tmp_path / "tts" / "bakeoff" / system / "ne"
            folder.mkdir(parents=True, exist_ok=True)
            t = np.arange(24000) / 24000
            save_wav(folder / f"{item}.wav", (0.02 * (k + 1) * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 24000)
    (data / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_each_sentence_hides_all_four_versions_in_a_fixed_order():
    systems = list(listen.ROUNDS["ft1"]["systems"])
    for item in listen.ITEMS:
        assert sorted(listen.order("ft1", item)) == sorted(systems) and listen.order("ft1", item) == listen.order("ft1", item)
    assert len({tuple(listen.order("ft1", i)) for i in listen.ITEMS}) > 1


def test_clips_play_at_the_same_loudness(tmp_path, monkeypatch):
    _lab(tmp_path, monkeypatch)
    levels = []
    for letter in "ABCD":
        with wave.open(io.BytesIO(listen.clip_bytes("ft1", listen.ITEMS[0], letter))) as w:
            a = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 2 ** 15
        levels.append(20 * np.log10(np.sqrt(np.mean(a ** 2))))
    assert max(levels) - min(levels) < 0.5


def test_names_show_only_after_every_clip_is_rated(tmp_path, monkeypatch):
    _lab(tmp_path, monkeypatch)
    for item in listen.ITEMS:
        for letter in "ABCD":
            assert not listen.state("ft1")["finished"] and "results" not in listen.state("ft1")
            real = listen.order("ft1", item).index("real") == "ABCD".index(letter)
            listen.rate("ft1", item, letter, 5 if real else 2, 4, False)
    s = listen.state("ft1")
    assert s["finished"] and s["results"]["real"]["like"] == 5 and s["results"]["real"]["rated_most_like_you"] == 12
    assert s["results"]["omnivoice"]["like"] == 2


def test_every_clip_plays_at_the_same_rate(tmp_path, monkeypatch):
    _lab(tmp_path, monkeypatch)
    save_wav(tmp_path / "voice" / "step1" / "dataset" / "wavs" / f"{listen.ITEMS[0]}.wav", np.zeros(48000, np.float32) + 0.01, 48000)
    for letter in "ABCD":
        with wave.open(io.BytesIO(listen.clip_bytes("ft1", listen.ITEMS[0], letter))) as w:
            assert w.getframerate() == listen.RATE

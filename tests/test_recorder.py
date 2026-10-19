"""The voice recording page's server: WAV files, take checks and what's left to record."""

import json
import wave

import numpy as np
import pytest

from lab.recorder import server as srv

SR = 48000


@pytest.fixture
def lab(tmp_path):
    sentences = tmp_path / "sentences_try.jsonl"
    rows = [{"id": "ne-001", "lang": "ne", "set": "train", "text": "म भोलि आउँछु।"},
            {"id": "en-001", "lang": "en", "set": "train", "text": "See you tomorrow."},
            {"id": "test-en-01", "lang": "en", "set": "test", "text": "Thank you all."}]
    sentences.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    srv.configure(sentences)
    srv._engines.clear()  # no recognizers: only level and noise are checked
    assert str(srv.OUT).startswith(str(tmp_path))  # never the real ~/Documents
    return rows


def _voice(secs, level=0.1, noise=0.0005, lead=0.5, tail=0.5):
    rng = np.random.default_rng(1)
    t = np.arange(int(secs * SR)) / SR
    speech = (level * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    audio = np.concatenate([np.zeros(int(lead * SR), np.float32), speech, np.zeros(int(tail * SR), np.float32)])
    return audio + rng.normal(0, noise, len(audio)).astype(np.float32)


def test_takes_are_saved_as_24_bit_at_the_recorded_rate(tmp_path):
    audio = np.array([0.0, 0.5, -0.5, 0.999, -1.0], np.float32)
    path = tmp_path / "x.wav"
    srv.save_wav(path, audio, SR)
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()) == (SR, 3, 1, 5)
        raw = np.frombuffer(w.readframes(5), np.uint8).reshape(-1, 3)
    back = (np.pad(raw, ((0, 0), (1, 0))).view("<i4").ravel() >> 8) / 2 ** 23
    assert np.allclose(back, audio, atol=2 ** -22)


def test_a_clean_take_passes_and_problems_are_named(lab):
    assert srv.check(_voice(2.0), SR, lab[0])["good"]
    loud = srv.check(_voice(2.0, level=1.0), SR, lab[0])
    assert not loud["good"] and any("loud" in p for p in loud["problems"])
    quiet = srv.check(_voice(2.0, level=0.005), SR, lab[0])
    assert any("quiet" in p for p in quiet["problems"])
    cut = srv.check(_voice(2.0, tail=0.0), SR, lab[0])  # stops mid-sound
    assert any("still speaking" in p for p in cut["problems"])
    long_cut = srv.check(_voice(20.0, lead=0.3, tail=0.0), SR, lab[0])  # a paragraph: almost no silence
    assert any("still speaking" in p for p in long_cut["problems"])
    noisy = srv.check(_voice(2.0, noise=0.02), SR, lab[0])
    assert any("Noisy" in p for p in noisy["problems"])


def test_what_was_heard_is_compared_with_the_sentence(lab, monkeypatch):
    monkeypatch.setattr(srv, "heard", lambda audio, sr, lang: "See you to see you tomorrow.")
    r = srv.check(_voice(2.0), SR, lab[1])
    assert r["extra_words"] >= 2 and not r["good"]  # a false start shows up as extra words
    monkeypatch.setattr(srv, "heard", lambda audio, sr, lang: "See you tomorrow")
    assert srv.check(_voice(2.0), SR, lab[1])["good"]


def test_keep_skip_and_redo_decide_what_comes_next(lab):
    assert srv.state()["next"]["id"] == "ne-001"
    srv.log({"event": "take", "id": "ne-001", "file": "ne-001_1.wav", "secs": 3.0})
    srv.log({"event": "keep", "id": "ne-001", "file": "ne-001_1.wav"})
    s = srv.state()
    assert s["next"]["id"] == "en-001" and s["done"] == 1 and s["minutes"] == {"ne train": 0.1}
    srv.log({"event": "skip", "id": "en-001"})
    assert srv.state()["next"]["id"] == "test-en-01" and srv.state()["last"] == "en-001"
    srv.log({"event": "unkeep", "id": "ne-001"})  # "Redo previous" brings a sentence back
    assert srv.state()["next"]["id"] == "ne-001"


def test_room_check_tells_quiet_from_noisy(lab):
    rng = np.random.default_rng(0)
    assert srv.room(rng.normal(0, 0.0003, SR * 2).astype(np.float32), SR)["verdict"] == "quiet"
    assert srv.room(rng.normal(0, 0.01, SR * 2).astype(np.float32), SR)["verdict"] == "noisy"


def test_rumble_under_the_voice_does_not_count_as_noise(lab):
    t = np.arange(SR * 2) / SR
    hum = (0.01 * np.sin(2 * np.pi * 40 * t)).astype(np.float32)  # -40 dBFS at 40 Hz, like the air conditioning
    assert srv.room(hum, SR)["verdict"] == "quiet"
    take = _voice(2.0)
    take = take + (0.01 * np.sin(2 * np.pi * 40 * np.arange(len(take)) / SR)).astype(np.float32)
    assert srv.check(take, SR, lab[0])["good"]


def test_whisper_is_kept_from_writing_digits():
    class Tokenizer:
        pieces = ["hello", " 7", ".40", " seven", "%", "<|0.00|>"]

        def get_vocab_size(self):
            return len(self.pieces)

        def decode(self, ids):
            return "" if self.pieces[ids[0]].startswith("<|") else self.pieces[ids[0]]  # special tokens decode to ""

    assert srv.digit_tokens(Tokenizer()) == [1, 2, 4]


def test_review_lists_kept_takes_heard_differently_until_answered(lab):
    rows = lab + [{"id": "mx-001", "lang": "mixed", "set": "train", "text": "आजको meeting मा छलफल भयो।"}]
    srv.SENTENCES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for row, file, heard in [(rows[0], "ne-001_1.wav", "म भोलि आउँछु"),           # heard as written
                             (rows[1], "en-001_1.wav", "See you to see you tomorrow"),  # extra words
                             (rows[2], "test-en-01_1.wav", "Thank you all"),
                             (rows[3], "mx-001_1.wav", "आजको मिटिङमा छलफल भयो")]:  # English word written in Devanagari
        srv.log({"event": "take", "id": row["id"], "file": file, "heard": heard, "secs": 2.0})
        srv.log({"event": "keep", "id": row["id"], "file": file})
    assert [i["id"] for i in srv.review_items()] == ["en-001"]
    srv.log({"event": "said", "id": "en-001", "file": "en-001_1.wav", "text": "See you to see you tomorrow."})
    item = srv.review_items()[0]
    assert item["said"] == "See you to see you tomorrow."  # still listed, now with the answer
    srv.log({"event": "unkeep", "id": "en-001"})  # "record it again"
    assert srv.review_items() == [] and srv.state()["next"]["id"] == "en-001"


def test_mixed_takes_compare_nepali_words_letter_by_letter():
    marks = srv.mixed_words("Server down भएकाले website एक पटक खुल्दैन।", "सर्भर डाउन भएकोले वेबसाइट एकपटक खुल्दैन")
    assert [m.text for m in marks if m.status != srv.OK] == ["भएकाले"]

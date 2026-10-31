"""Live transcript pieces, speaker groups and turns, with stand-in engines."""

import numpy as np

from just_notes import live


class Voices:
    """Stand-in for CAM++: the piece's first sample says whose voice it is."""

    def extract_embedding(self, piece):
        e = np.zeros(4, np.float32)
        e[int(round(piece[0] * 10)) % 4] = 1.0
        return e


def _piece(voice, secs=2.0):
    a = np.full(int(secs * live.SAMPLE_RATE), 0.1, np.float32)
    a[0] = voice / 10
    return a


def test_voices_become_speakers_in_order_and_crumbs_join_the_closest():
    sp = live.Speakers(Voices())
    got = [sp.assign(_piece(v)) for v in (1, 2, 1, 3)]
    assert got == ["S1", "S2", "S1", "S3"]
    assert sp.assign(np.zeros(100, np.float32)) == "S3"  # too short to tell: the last speaker
    many = live.Speakers(Voices())
    for v in [1] * 30 + [2] * 30 + [3]:  # voice 3 says one short thing
        many.assign(_piece(v))
    names = many.final_names()
    assert names["S1"] == "S1" and names["S2"] == "S2" and names["S3"] in ("S1", "S2")


def test_speakers_recognize_enrolled_voice_profile():
    # Vector matching Voice 1 (round(piece[0]*10)%4 == 1)
    enrolled_emb = np.zeros(4, np.float32)
    enrolled_emb[1] = 1.0

    sp = live.Speakers(Voices(), enrolled_name="Me", enrolled_emb=enrolled_emb)
    for _ in range(5):
        sp.assign(_piece(1))
        sp.assign(_piece(2))

    names = sp.final_names()
    assert names["S1"] == "Me"
    assert names["S2"] == "S2"


def test_lines_join_into_turns_per_speaker():
    lines = [live.Line(0, 2, "Hello", "en", "S1"), live.Line(2.5, 4, "everyone.", "en", "S1"),
             live.Line(4.2, 6, "नमस्ते", "ne", "S2"), live.Line(9, 10, "Okay", "en", "S2"), live.Line(10.5, 11, "छ", "ne", "S2")]
    assert live.turns(lines) == [
        {"speaker": "S1", "start": 0, "end": 4, "text": "Hello everyone.", "lang": "en"},
        {"speaker": "S2", "start": 4.2, "end": 6, "text": "नमस्ते", "lang": "ne"},
        {"speaker": "S2", "start": 9, "end": 11, "text": "Okay छ", "lang": "mixed"}]  # a 3 s gap starts a new turn


def test_nepali_pieces_go_to_kriti_and_english_ones_to_the_english_engine():
    class Kriti:
        def transcribe(self, audio, language=None):
            return "नमस्ते"

    class English:
        def transcribe(self, audio, language="en", confidences=None):
            if confidences is not None:
                confidences.extend([0.95, 0.95])
            return "Hello there"

    audio = np.concatenate([_piece(1, 3), np.zeros(16000, np.float32), _piece(1, 3)])
    # how many pieces the pause detector cuts is its business: every piece must be routed the same way
    ne = live.LiveTranscriber(Kriti(), None, None, "ne").finish(audio)
    mixed = live.LiveTranscriber(Kriti(), English(), None, "mixed").finish(audio)  # Apple-sure English wins
    en = live.LiveTranscriber(None, English(), None, "en").finish(audio)
    assert ne and {(l.text, l.lang) for l in ne} == {("नमस्ते", "ne")}
    assert mixed and {(l.text, l.lang) for l in mixed} == {("Hello there", "en")}
    assert en and {(l.text, l.lang) for l in en} == {("Hello there", "en")}

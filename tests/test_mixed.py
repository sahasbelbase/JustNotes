"""Mixed Nepali + English per stretch of speech (ported from Just Talk's Mixed-mode tests)."""

import numpy as np

from just_notes.audio.vad import VoiceActivityDetector
from just_notes.stt.long_form import EarlyPieces
from just_notes.stt.mixed import MIXED_PIECE_SEC, MixedTranscriber, segment_runs, translate_segments
from just_notes.text.scoring import language_words, sound_overlap


class Apple:
    def transcribe(self, piece, language=None, confidences=None):
        if piece.max() > 0.15:
            confidences.append(0.9)
            return "So my name is Sahas and I am from Kathmandu."
        confidences.append(0.3)
        return "Hello Kesha Hur Bouklieva"


class Kriti:
    def transcribe(self, piece, language=None):
        if piece.max() > 0.15:
            return "सो माइ नेम इज सहस एन्ड आई एम फ्रम काठमाडौँ"
        return "म भोलि अफिस जान्छु" if piece.max() > 0.11 else "हेलो के छ हलखबर भोक लागिरहेको छ"


NEPALI = "हेलो के छ हलखबर भोक लागिरहेको छ"
ENGLISH = "So my name is Sahas and I am from Kathmandu."


def _nepali_then_english(sec=10):
    """Nepali-ish audio, a pause, English-ish audio: one cut at the pause."""
    quiet = np.zeros(8000, np.float32)
    return np.concatenate([np.full(16000 * sec, 0.1, np.float32), quiet, np.full(16000 * sec, 0.2, np.float32)])


def test_mixed_recording_is_routed_per_stretch_of_speech():
    mixed = MixedTranscriber(Apple(), Kriti())
    assert mixed.transcribe(_nepali_then_english(sec=5)) == [(NEPALI, "ne"), (ENGLISH, "en")]


def test_timed_segments_say_where_each_stretch_is():
    mixed = MixedTranscriber(Apple(), Kriti())
    segments = mixed.transcribe(_nepali_then_english(sec=5), timed=True)
    assert [(text, lang) for _, _, text, lang in segments] == [(NEPALI, "ne"), (ENGLISH, "en")]
    (s1, e1, _, _), (s2, e2, _, _) = segments
    assert 0 <= s1 < e1 <= s2 < e2 <= 16000 * 10 + 8000
    assert abs(e1 / 16000 - 5) < 0.6 and abs(s2 / 16000 - 5.5) < 0.6  # the cut is at the pause


def test_stretches_recognized_early_are_not_redone():
    mixed = MixedTranscriber(Apple(), Kriti())
    audio = _nepali_then_english(sec=5)
    calls = []
    early = EarlyPieces(lambda a: calls.append(len(a)) or mixed.piece(a), max_piece_sec=MIXED_PIECE_SEC)
    early.update(audio[: 16000 * 9])  # the Nepali stretch is finished; the English one isn't yet
    assert len(early) == 1 and len(calls) == 1
    assert mixed.transcribe(audio, early) == [(NEPALI, "ne"), (ENGLISH, "en")]
    assert len(calls) == 2  # only the English stretch was left after the recording stopped


def test_live_preview_shows_english_stretches_in_english():
    mixed = MixedTranscriber(Apple(), Kriti())
    quiet = np.zeros(8000, np.float32)
    audio = np.concatenate([np.full(16000 * 5, 0.2, np.float32), quiet, np.full(16000 * 3, 0.1, np.float32)])
    pieces = mixed.early_pieces()
    pieces.update(audio)  # the English stretch is finished; the Nepali one is still being spoken
    assert mixed.preview(pieces, audio, lambda a: Kriti().transcribe(a)) == f"{ENGLISH} {NEPALI}"


def test_early_pieces_cut_the_same_pieces_as_split_on_pauses():
    rng = np.random.default_rng(0)
    audio = np.concatenate([np.concatenate([rng.normal(0, 0.1, 16000 * n).astype(np.float32), np.zeros(4000, np.float32)])
                            for n in (3, 6, 2, 9, 4, 7)])
    early = EarlyPieces(lambda a: len(a), max_piece_sec=8.0)
    for end in range(16000, len(audio), 8000):  # the recording growing every half second
        early.update(audio[:end])
    spans = [(a, b) for a, b, _ in early.finish(audio)]
    assert [audio[a:b].tolist() for a, b in spans] == [
        c.tolist() for c in VoiceActivityDetector.split_on_pauses(audio, max_chunk_sec=8.0, min_chunk_sec=1.0)
    ]
    early.update(audio)  # after finish, nothing more is added
    assert len(early) == len(spans)


def test_english_that_apple_was_unsure_of_is_still_english_when_kriti_wrote_english_words():
    """Long English story: Apple at 0.49-0.74 with repeated words, so these went to Kriti and
    the model invented sentences. Kriti's own words (द, एन्ड, इज, no Nepali) say it was English."""
    english_story = ("Although he said and disappeared in the clouds the next morning", 0.49,
                     "अभोभ ही सेड एन्ड डिसिप्लिन इन टु क्लाउड द नेक्स्ट मर्निङ रोहन")
    nepali_story = ("This bike start got office going", 0.54, "त्यसपछि मैले बाइक स्टार्ट गरेँ र म अफिस गएँ")
    sure_apple = ("The boy who", 0.97, "कुटिर दबाइ")
    segments = MixedTranscriber.segments_from([(0, 16000, r) for r in (english_story, nepali_story, sure_apple)])
    assert [lang for _, lang in segments] == ["en", "ne", "en"]


def test_language_words_tell_kriti_english_from_nepali():
    en, ne = language_words("एन्ड द लेक लुक्स लाइक एन वाइज ए")
    assert en >= 0.3 and ne == 0
    en, ne = language_words("छ महिना अगाडि म एउटा ताल गएको थिएँ")
    assert en == 0 and ne > 0


def test_sound_overlap_separates_same_speech_from_different_speech():
    kriti = "हेलो क्यान यु हेल मी विद दिस फर्स्ट आइ वान्ट यु टु लिस्ट डाउन फाइभ अफ माइ आइटम्स्"
    assert sound_overlap("Hello, can you help me with this? First, I want you to list down five of my items.", kriti) > 0.8
    nepali = "के खाने होला आज कस्तो मोमो खान मन लागिरहेको छ"
    assert sound_overlap("I want to eat something today and I am hungry", nepali) < 0.4
    assert sound_overlap("", nepali) == 0.0


def test_nepali_stretches_are_translated_and_english_ones_cleaned_up():
    calls = []

    def run_local(lang, text):
        calls.append(("translate" if lang == "ne" else "cleanup", text))
        return {"ne": "Hello, how are you? I'm hungry.", "en": "So my name is Sahas. I push to git."}[lang], True, ""

    text, ok, _ = translate_segments(run_local, [(NEPALI, "ne"), ("So my name is Sahas", "en"), ("I push to get", "en")])
    assert ok and text == "Hello, how are you? I'm hungry. So my name is Sahas. I push to git."
    assert calls == [("translate", NEPALI), ("cleanup", "So my name is Sahas I push to get")]


def test_one_rejected_run_doesnt_send_the_whole_recording_out_raw():
    def run_local(lang, text):
        if lang == "ne":
            return text, False, "length doesn't match what was said"
        return "So today I found out.", True, ""

    text, ok, _ = translate_segments(run_local, [("so today i found out", "en"), ("अब यो", "ne")])
    assert ok and text == "So today I found out. अब यो।"
    assert translate_segments(lambda lang, text: (text, False, "rejected"), [("अब यो", "ne")])[1] is False


def test_long_speech_is_handled_a_few_stretches_at_a_time():
    """The on-device model drops sentences from 200-word Nepali, so runs are capped in words."""
    stretch = " ".join(["शब्द"] * 15)
    assert [(lang, len(text.split())) for lang, text in segment_runs([(stretch, "ne")] * 5 + [("So my name is Sahas", "en")])] == \
        [("ne", 30), ("ne", 30), ("ne", 15), ("en", 5)]
    words = " ".join(["word"] * 20)
    assert [len(text.split()) for _, text in segment_runs([(words, "en")] * 5)] == [40, 40, 20]


def test_runs_already_translated_are_not_translated_again():
    calls = []

    def run_local(lang, text):
        calls.append(lang)
        return "done.", True, ""

    segments = [(NEPALI, "ne"), (ENGLISH, "en")]
    done = {("ne", NEPALI): ("Hello, how are you? I'm hungry.", True, "")}
    text, ok, _ = translate_segments(run_local, segments, done)
    assert ok and text == "Hello, how are you? I'm hungry. done."
    assert calls == ["en"]


def test_invented_english_from_whisper_is_not_used():
    """Whisper looped "Please, please, ..." on a Nepali stretch of a simulated meeting; Kriti's text must win."""
    from just_notes.stt.mixed import MixedTranscriber, looks_invented

    loop = "Please, " * 150
    assert looks_invented(loop, 4.0)
    assert looks_invented("one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                          "fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two", 2.0)  # too fast
    assert not looks_invented("How slow are we talking about? On my machine it took almost five seconds.", 4.0)
    assert not looks_invented("No, no, no, that's not it.", 2.0)  # real repetition, too short to be a loop
    seg = MixedTranscriber.timed_segments([(0, 64000, (loop, 0.95, "साँझ सबैले कम्प्युटर बन्द गर्नुपर्छ"))])
    assert seg == [(0, 64000, "साँझ सबैले कम्प्युटर बन्द गर्नुपर्छ", "ne")]


VOCAB = frozenset("dashboard database update client seconds query translate sure take can it ali sake go china".split())


def test_english_words_inside_a_nepali_sentence_are_put_back():
    from just_notes.stt.mixed import merge_english_words

    kriti = [("हो", 0.0, 0.3), ("करिब", 0.4, 0.8), ("५", 0.9, 1.1), ("सेकेन्ड", 1.2, 1.8), ("लाग्छ", 1.9, 2.3)]
    english = [("Ho,", 0.0, 0.3, 0.3), ("carry", 0.4, 0.8, 0.4), ("5", 0.9, 1.1, 0.6), ("seconds", 1.2, 1.8, 0.92),
               ("lack", 1.9, 2.3, 0.5)]
    assert merge_english_words("हो करिब ५ सेकेन्ड लाग्छ", kriti, english, VOCAB) == "हो करिब ५ seconds लाग्छ"


def test_a_nepali_ending_stays_on_the_english_word():
    from just_notes.stt.mixed import merge_english_words

    kriti = [("म", 0.0, 0.2), ("डास्टबर्डको", 0.3, 1.2), ("अपडेट", 1.3, 1.8), ("दिन्छु", 1.9, 2.4)]
    english = [("my", 0.0, 0.2, 0.4), ("dashboard", 0.3, 1.0, 0.88), ("call", 1.0, 1.2, 0.3), ("update", 1.3, 1.8, 0.81),
               ("Dintu", 1.9, 2.4, 0.75)]
    assert merge_english_words("म डास्टबर्डको अपडेट दिन्छु", kriti, english, VOCAB) == "म dashboard को update दिन्छु"


def test_nepali_words_whisper_heard_as_english_stay_nepali():
    """Whisper writes Nepali as English-looking words that sound like Kriti's: "Dintu", "Ali", "go if China"."""
    from just_notes.stt.mixed import merge_english_words

    kriti = [("अझै", 0.0, 0.4), ("अलि", 0.5, 0.8), ("अहिलेको", 0.9, 1.5), ("इफै", 1.6, 2.0), ("छैन", 2.1, 2.4)]
    english = [("Ajay", 0.0, 0.4, 0.6), ("Ali", 0.5, 0.8, 0.8), ("go", 0.9, 1.5, 0.7), ("if", 1.6, 1.8, 0.7),
               ("China", 1.8, 2.4, 0.75)]
    text = "अझै अलि अहिलेको इफै छैन"
    assert merge_english_words(text, kriti, english, VOCAB) == text
    assert merge_english_words(text, kriti, english, None) == text  # no vocabulary: nothing merged


def test_merging_never_drops_a_word():
    """Sure's time window also covered Kriti's आई; आई must not vanish with it."""
    from just_notes.stt.mixed import merge_english_words

    kriti = [("स्योर", 0.0, 0.5), ("आई", 0.45, 0.7), ("क्यान", 0.75, 1.1), ("टेक", 1.15, 1.4), ("इट", 1.45, 1.6)]
    english = [("Sure,", 0.0, 0.55, 0.95), ("I", 0.55, 0.7, 0.6), ("can", 0.75, 1.1, 0.95), ("take", 1.15, 1.4, 0.95),
               ("it.", 1.45, 1.6, 0.95)]
    out = merge_english_words("स्योर आई क्यान टेक इट", kriti, english, VOCAB)
    assert out.split()[1] == "आई" and len(out.split()) == 5


def test_kriti_reports_word_times_with_the_same_text(monkeypatch):
    """transcribe_timed() must give exactly transcribe()'s text, so routing doesn't change."""
    import numpy as np

    from just_notes.stt.kriti_onnx import KritiOnnx

    model = KritiOnnx.__new__(KritiOnnx)
    model.tokens = ["▁हो", "▁कर", "िब", "▁छ"]
    model.blank = 4
    model.head = None
    model.features = lambda audio: np.zeros((80, 100), np.float32)
    model.encode = lambda feats: np.zeros((512, 25), np.float32)

    def greedy(encoded, frames=None):
        ids, at = [0, 1, 2, 3], [2, 8, 9, 20]
        if frames is not None:
            frames.extend(at)
        return ids

    model.greedy_ids = greedy
    audio = np.zeros(16000, np.float32)
    text, words = model.transcribe_timed(audio)
    assert text == model.transcribe(audio) == "हो करिब छ"
    assert [w for w, _, _ in words] == ["हो", "करिब", "छ"]
    assert words[1][1] == 8 * 0.04 and abs(words[1][2] - 10 * 0.04) < 1e-9  # 25 frames over 1 s

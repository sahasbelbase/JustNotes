"""Numbers and dates are found in the transcript as said, in English and Nepali."""

from just_notes.notes.numbers import numbers_and_dates


def values(text):
    return [n["value"] for n in numbers_and_dates([{"speaker": "S1", "start": 75, "text": text}])]


def test_english_numbers_prices_percentages_and_dates():
    assert values("The remote costs twelve fifty euros and we sell it for 25 euros.") == ["twelve fifty", "25"]
    assert values("About eighty percent is done, launch on the 20th, review at 9:30 next week.") == \
        ["eighty percent", "20th", "9:30 next week"]  # one moment, kept together
    assert values("Can we meet on Friday or Monday?") == ["Friday", "Monday"]
    assert values("We have $1,200 left, that's 15% of the budget.") == ["$1,200", "15%"]
    assert values("The one thing I may want is a second look.") == []  # "one", "may" and "second" are everyday words
    assert values("Maybe two or three of them, in two weeks, about five hundred.") == ["two weeks", "five hundred"]
    assert values("So we'll go through those. Three presentations, yeah.") == ["Three presentations"]


def test_nepali_numbers_and_dates_with_their_endings():
    assert values("प्रशिक्षण कार्यक्रम असोज पन्ध्र गतेदेखि सुरु हुन्छ।") == ["असोज पन्ध्र गतेदेखि"]
    assert values("रामले मन्डेसम्म डकुमेन्टेसन अपडेट गर्ने") == ["मन्डेसम्म"]
    assert values("मोबाइलको ब्याट्री १० प्रतिशत मात्र बाँकी छ") == ["१० प्रतिशत"]
    assert values("अर्को हप्ता दुईवटा बैठक छन्, भोलि बिदा छ।") == ["अर्को हप्ता दुईवटा", "भोलि"]
    assert values("दुई तीन जना आउलान्, पाँच दिन लाग्छ।") == ["दुई तीन जना", "पाँच दिन"]
    assert values("यो नयाँ नौलो कुरा छ") == []  # "नौ" (nine) only as a word, not inside "नौलो"


def test_each_value_keeps_its_line_speaker_and_time():
    got = numbers_and_dates([{"speaker": "S2", "start": 754, "text": "Fine. We launch on the twentieth if payments pass."}])
    assert got == [{"value": "twentieth", "text": "Fine. We launch on the twentieth if payments pass.", "speaker": "S2", "at": "12:34"}]

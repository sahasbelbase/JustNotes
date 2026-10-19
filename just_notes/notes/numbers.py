"""Numbers and dates said in a meeting, found in the transcript itself, never written by a model.

Each one comes with the line it was said in, who said it and when, so a price, a percentage or a
deadline can't be changed on the way into the notes. English and Nepali, in digits or words:
"twelve fifty", "80%", "Friday", "पन्ध्र गते", "सोमबारसम्म", "मन्डेसम्म" (Monday, as Kriti writes it).
"""

from __future__ import annotations

import re
from typing import List

_EN_NUMBERS = set(("two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
                   "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion "
                   "lakh crore half third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth twentieth thirtieth").split())
_EN_JOINERS = {"and", "point", "percent", "per", "cent", "o'clock", "am", "pm", "a"}  # inside a run of number words
_EN_SMALL = set("two three four five six seven eight nine half".split())
# A small number on its own ("two or three of them") is chatter; with a unit after it, it's a fact
_EN_UNITS = set(("percent euro euros dollar dollars pound pounds rupee rupees rs cents k thousand million hours hour minutes "
                 "minute days day weeks week months month years year people persons times o'clock am pm gb mb items units "
                 "pieces buttons meetings").split())
_NOT_PLURAL = set("this these those was has does goes always perhaps unless thus plus less yes".split())
_NE_SMALL = set("दुई तीन तिन चार पाँच पांच सात आठ नौ आधा डेढ अढाई".split())
_NE_UNITS = set("रुपैयाँ रुपियाँ प्रतिशत दिन हप्ता महिना वर्ष साल घन्टा मिनेट गते जना वटा बजे हजार लाख करोड डलर".split())
_EN_DATES = set(("monday tuesday wednesday thursday friday saturday sunday january february march april june july august "
                 "september october november december tomorrow tonight weekend").split())
_EN_RELATIVE = re.compile(r"\b(?:next|this|last|end of (?:the )?)\s?(?:week|month|year|quarter|sprint)\b", re.I)
_EN_DIGITS = re.compile(r"(?:[$€£₹]\s?|\b(?:rs\.?|npr)\s?)?\b\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th)?(?:\s?(?:%|percent|per cent|k\b|am\b|pm\b))?"
                        r"|\b\d{1,2}:\d{2}\b", re.I)

_NE_NUMBERS = set(("दुई तीन तिन चार पाँच पांच सात आठ नौ दस एघार बाह्र तेह्र चौध पन्ध्र सोह्र सत्र अठार उन्नाइस बीस बिस एक्काइस "
                   "बाइस तेइस चौबीस पच्चीस तीस तिस पैँतीस चालीस पैँतालिस पचास साठी सत्तरी असी नब्बे सय हजार लाख करोड आधा "
                   "डेढ अढाई प्रतिशत").split())
_NE_DATES = set(("आइतबार सोमबार मंगलबार मङ्गलबार बुधबार बिहीबार बिहिबार शुक्रबार शनिबार मन्डे ट्युजडे वेड्नेसडे थर्सडे फ्राइडे "
                 "स्याटरडे सन्डे बैशाख वैशाख जेठ असार साउन श्रावण भदौ असोज कात्तिक कार्तिक मंसिर पुस माघ फागुन चैत भोलि पर्सि "
                 "गते").split())
_NE_RELATIVE = re.compile(r"(?:अर्को|यो|गत|आउँदो)\s+(?:हप्ता|महिना|साल|वर्ष)\S*")
# Endings Nepali joins to a word ("सोमबारसम्म", "दुईवटा", "पन्ध्र गतेदेखि"), stripped before looking a word up
_NE_SUFFIXES = ("सम्म", "देखि", "भित्र", "पछि", "अघि", "वटा", "जना", "बजे", "को", "का", "की", "मा", "ले", "लाई", "बाट", "नै", "मै")
_DEV_DIGITS = re.compile(r"[०-९][०-९,]*(?:\.[०-९]+)?")
_WORD = re.compile(r"[A-Za-z']+|[ऀ-ॣ०-ॿ]+")


def _ne_stem(word: str) -> str:
    changed = True
    while changed:
        changed = False
        for suffix in _NE_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 1:
                word = word[: -len(suffix)]
                changed = True
    return word


def _spans(text: str) -> List[tuple]:
    """(start, end) of every number or date in a line, neighbouring ones joined ("twelve fifty", "पन्ध्र गते").
    A run of small number words only counts with a unit right after it ("two weeks", "पाँच जना")."""
    found = [(*m.span(), True) for m in _EN_DIGITS.finditer(text)]  # (start, end, counts on its own)
    found += [(*m.span(), True) for m in _DEV_DIGITS.finditer(text)]
    found += [(*m.span(), True) for m in _EN_RELATIVE.finditer(text)]
    found += [(*m.span(), True) for m in _NE_RELATIVE.finditer(text)]
    words = list(_WORD.finditer(text))
    for i, m in enumerate(words):
        w = m.group(0)
        low = w.lower()
        if low in _EN_NUMBERS or low in _EN_DATES or (w == "May" and i + 1 < len(words) and words[i + 1].group(0)[:1].isdigit()):
            found.append((*m.span(), low not in _EN_SMALL))
        elif low in _EN_JOINERS and 0 < i < len(words) - 1 and words[i - 1].group(0).lower() in _EN_NUMBERS \
                and (words[i + 1].group(0).lower() in _EN_NUMBERS or low in ("percent", "o'clock", "am", "pm")):
            found.append((*m.span(), low in ("percent", "o'clock", "am", "pm")))
        elif low in ("percent", "o'clock") and i and words[i - 1].group(0).lower() in _EN_NUMBERS:
            found.append((*m.span(), True))
        else:
            stem = _ne_stem(w)
            if stem in _NE_NUMBERS or stem in _NE_DATES:
                with_unit = stem != w and any(w.endswith(u) for u in ("वटा", "जना", "बजे"))  # "दुईवटा"
                found.append((*m.span(), stem not in _NE_SMALL or with_unit))
    found.sort()
    joined: List[list] = []
    for start, end, strong in found:
        if joined and start <= joined[-1][1] + 1:  # touching or one space apart
            joined[-1][1] = max(joined[-1][1], end)
            joined[-1][2] = joined[-1][2] or strong
        else:
            joined.append([start, end, strong])
    out = []
    for start, end, strong in joined:
        if not strong:
            after = _WORD.match(text, end + 1) if end + 1 < len(text) else None
            unit = after.group(0) if after else ""
            plural = len(unit) > 3 and unit.lower().endswith("s") and unit.lower() not in _NOT_PLURAL  # "three presentations"
            if unit.lower() in _EN_UNITS or plural or _ne_stem(unit) in _NE_UNITS:
                end, strong = after.end(), True
        if strong:
            out.append((start, end))
    return out


def numbers_and_dates(transcript: List[dict], clock=None) -> List[dict]:
    """[{"value", "text", "speaker", "at"}] in the order they were said. `text` is the line, cut to about
    120 characters around the value."""
    if clock is None:
        from .summarize import clock
    out = []
    for line in transcript:
        text = line.get("text") or ""
        seen = set()
        for start, end in _spans(text):
            value = text[start:end].strip(" ,")
            if not value or value.lower() in ("a", "and", "point") or value.lower() in seen:
                continue
            seen.add(value.lower())
            a, b = max(0, start - 60), min(len(text), end + 60)
            context = ("…" if a else "") + text[a:b].strip() + ("…" if b < len(text) else "")
            out.append({"value": value, "text": context, "speaker": line.get("speaker", ""), "at": clock(line.get("start", 0))})
    return out

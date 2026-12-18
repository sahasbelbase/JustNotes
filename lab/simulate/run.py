"""Run simulated meetings through the app's real recording path and score what comes out.

Same engines and the same flow as the recording screen: Kriti + the English engine + CAM++ speakers, audio fed
to LiveTranscriber every 1.5 s while "recording", then finish() after Stop (as the --selftest mode does).

  PYTHONPATH=. uv run python lab/simulate/run.py [ids...] [--variant clean room] [--lang auto|mixed|ne|en]

--lang auto (default) records each meeting in the app's default "Nepali and English" (mixed) setting, the way
most people will use it. Scores per run:
  wer      word error rate over the whole meeting (lower is better; English and mixed)
  cer      character error rate (lower is better; the fair score for Nepali, whose words are long)
  speaker  share of speech time given to the right person, after matching app labels to people
  found    speakers the app found vs. people in the meeting
  feed_rtf share of the meeting the app spent working while recording (below 1.0 means it keeps up live)
  stop_sec seconds of waiting after Stop before the transcript is complete
Writes <sim>/<id>/<variant>.<lang>.result.json and <sim>/report.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SIM = Path.home() / "Documents" / "JustNotes-lab" / "sim"
SR = 16000

# Kriti writes numbers as digits; the scripts spell them out. Map the ones the scripts use so a correct "१५"
# isn't counted as an error. (Only for scoring; nothing in the app changes.)
NE_NUMBERS = {"पन्ध्र": "१५", "बीस": "२०", "नब्बे": "९०", "असी": "८०", "पच्चीस": "२५", "चौबीस": "२४", "तीन": "३",
              "दुई": "२", "पाँच": "५", "एक": "१"}
EN_NUMBERS = {"twelve": "12", "eighty": "80", "twentieth": "20th", "twenty second": "22nd", "five": "5", "three": "3"}


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def norm_words(text: str) -> list:
    t = unicodedata.normalize("NFC", text.lower())
    t = re.sub(r"[।॥,.?!:;\"'“”‘’()\-–—]", " ", t)
    t = t.replace("%", " percent")
    for k, v in EN_NUMBERS.items():
        t = re.sub(rf"\b{k}\b", v, t)
    words = t.split()
    return [NE_NUMBERS.get(w, w) for w in words]


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def error_rates(ref: str, hyp: str) -> tuple:
    rw, hw = norm_words(ref), norm_words(hyp)
    wer = edit_distance(rw, hw) / max(1, len(rw))
    rc, hc = list("".join(rw)), list("".join(hw))
    cer = edit_distance(rc, hc) / max(1, len(rc))
    return round(wer, 3), round(cer, 3)


def speaker_score(truth: list, lines: list) -> dict:
    from scipy.optimize import linear_sum_assignment

    people = sorted({t["speaker"] for t in truth})
    labels = sorted({l["speaker"] for l in lines})
    if not labels:
        return {"speaker": 0.0, "found": 0, "people": len(people), "map": {}}
    m = np.zeros((len(people), len(labels)))
    for t in truth:
        for l in lines:
            ov = min(t["end"], l["end"]) - max(t["start"], l["start"])
            if ov > 0:
                m[people.index(t["speaker"]), labels.index(l["speaker"])] += ov
    r, c = linear_sum_assignment(-m)
    total = sum(t["end"] - t["start"] for t in truth)
    right = float(m[r, c].sum())
    return {"speaker": round(right / total, 3), "found": len(labels), "people": len(people),
            "map": {labels[j]: people[i] for i, j in zip(r, c)}}


def per_turn(truth: list, lines: list, mapping: dict) -> list:
    out = []
    for t in truth:
        got = [l for l in lines if t["start"] - 0.3 <= (l["start"] + l["end"]) / 2 <= t["end"] + 0.3]
        hyp = " ".join(l["text"] for l in got)
        wer, cer = error_rates(t["text"], hyp)
        out.append({"who": t["speaker"], "said": t["text"], "heard": hyp, "heard_as": sorted({mapping.get(l["speaker"], l["speaker"]) for l in got}),
                    "wer": wer, "cer": cer})
    return out


class Engines:
    def __init__(self):
        from just_notes.audio.speaker_recognizer import SpeakerRecognizer
        from just_notes.live import english_engine
        from just_notes.paths import model_home
        from just_notes.stt.kriti_engine import KritiEngine

        self.kriti = KritiEngine(model_home("kriti-onnx-v1"))
        assert self.kriti.load(), "Kriti didn't load"
        self.english, self.english_name = english_engine(ask=False)
        rec = SpeakerRecognizer()
        self.recognizer = rec if rec.is_available() else None


def run_one(eng: Engines, d: Path, variant: str, lang: str) -> dict:
    from just_notes.live import LiveTranscriber, Speakers, turns

    truth = json.loads((d / "truth.json").read_text(encoding="utf-8"))
    audio = read_wav(d / f"{variant}.wav")
    lang = truth["language"] if lang == "meeting" else ("mixed" if lang == "auto" else lang)
    live = LiveTranscriber(eng.kriti if lang != "en" else None, eng.english if lang != "ne" else None,
                           Speakers(eng.recognizer) if eng.recognizer else None, lang)
    # The recording screen's clock: every 1.5 s it feeds the audio so far, and skips a tick while the last feed is
    # still working, so a slow feed lets more audio pile up for the next one. Simulated without waiting in real time.
    sec = len(audio) / SR
    busy, t_audio = 0.0, 3.0
    while t_audio < sec:
        t = time.time()
        live.feed(audio[: int(t_audio * SR)])
        dt = time.time() - t
        busy += dt
        t_audio += max(1.5, dt)
    t1 = time.time()
    lines = [l.as_dict() for l in live.finish(audio)]
    t2 = time.time()
    t0 = t1 - busy
    ref = " ".join(t["text"] for t in truth["turns"])
    hyp = " ".join(l["text"] for l in lines)
    wer, cer = error_rates(ref, hyp)
    spk = speaker_score(truth["turns"], lines)
    res = {"id": truth["id"], "variant": variant, "lang": lang, "english_engine": eng.english_name, "audio_sec": round(sec, 1),
           "wer": wer, "cer": cer, **spk, "feed_rtf": round((t1 - t0) / sec, 2), "stop_sec": round(t2 - t1, 1),
           "langs": {k: sum(1 for l in lines if l["lang"] == k) for k in ("en", "ne")},
           "turns_found": len(turns(lines)), "turns_true": len(truth["turns"]),
           "per_turn": per_turn(truth["turns"], lines, spk["map"]), "lines": lines}
    (d / f"{variant}.{lang}.result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def report(results: list) -> str:
    out = ["# Just Notes simulated meetings", "", f"Run {time.strftime('%Y-%m-%d %H:%M')}. English engine: {results[0]['english_engine'] if results else '?'}.", "",
           "| Meeting | Audio | Setting | Length | WER | CER | Speaker time right | Speakers found / real | Turns found / real | Keeps up live (RTF) | Wait after Stop |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        out.append(f"| {r['id']} | {r['variant']} | {r['lang']} | {r['audio_sec']:.0f} s | {r['wer']:.0%} | {r['cer']:.0%} | {r['speaker']:.0%} | "
                   f"{r['found']} / {r['people']} | {r['turns_found']} / {r['turns_true']} | {r['feed_rtf']} | {r['stop_sec']} s |")
    for r in results:
        out += ["", f"## {r['id']} ({r['variant']}, {r['lang']})", "", "| Who | Said | Heard | Labelled as | WER |", "|---|---|---|---|---|"]
        for p in r["per_turn"]:
            out.append(f"| {p['who']} | {p['said']} | {p['heard'] or '(nothing)'} | {', '.join(p['heard_as'])} | {p['wer']:.0%} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--variant", nargs="+", default=["clean", "room"])
    ap.add_argument("--lang", default="auto", help="auto (app default: mixed) | meeting (the meeting's own language) | mixed | ne | en")
    ap.add_argument("--sim", type=Path, default=SIM)
    a = ap.parse_args()
    dirs = sorted(p for p in a.sim.iterdir() if (p / "truth.json").exists())
    if a.ids:
        dirs = [p for p in dirs if p.name in a.ids]
    eng = Engines()
    results = []
    for d in dirs:
        for v in a.variant:
            r = run_one(eng, d, v, a.lang)
            results.append(r)
            print(f"{r['id']:22} {v:5} {r['lang']:5} WER {r['wer']:.0%} CER {r['cer']:.0%} speaker {r['speaker']:.0%} "
                  f"found {r['found']}/{r['people']} rtf {r['feed_rtf']} stop {r['stop_sec']}s", flush=True)
    name = "report.md" if a.lang == "auto" else f"report.{a.lang}.md"
    (a.sim / name).write_text(report(results), encoding="utf-8")
    print(f"report: {a.sim / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

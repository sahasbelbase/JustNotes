"""End to end, after run.py: the app writes notes from each simulated meeting's transcript, and they are checked
against what the meeting script says was decided and who has to do what by when.

Same flow as a user: the transcript run.py got is saved (pipeline.finish_recording), the speakers are given their
names (as a user does, or as enrolled voices would), and the notes are written again with the names
(pipeline.rewrite_notes). Uses the notes model the app would use on this computer.

  PYTHONPATH=. uv run python lab/simulate/run.py              # transcripts first
  PYTHONPATH=. uv run python lab/simulate/notes_check.py [ids...] [--variant room]

Checks, per meeting:
  decisions     each expected decision found among the notes' decisions (most of its key words there)
  actions       each expected action item found with the right owner, the task's key words, and the deadline
  numbers       amounts said in the meeting appear correctly in the notes
  extra actions action items in the notes that match nothing in the script (possible inventions; read them)
Writes <sim>/<id>/<variant>.notes.json and <sim>/notes_report.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SIM = Path.home() / "Documents" / "JustNotes-lab" / "sim"

# Names as an English notes model may write them
ALIASES = {"राम": ["ram"], "सीता": ["sita", "seeta"], "हरि": ["hari"]}
STOP = set(("the a an and or to of for in on at by with is are be will would should can this that it its from as "
            "into after before about their them they we our you your his her has have had do does done get gets "
            "more next one all").split())
NUMBER_WORDS = {"twentieth": "20", "twenty-second": "22", "twenty second": "22", "twenty-fourth": "24",
                "twenty fourth": "24", "twenty-fifth": "25", "twenty fifth": "25"}


def words(text: str) -> set:
    t = str(text or "").lower()
    for k, v in NUMBER_WORDS.items():
        t = t.replace(k, v)
    t = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", t)
    return {w for w in re.findall(r"[a-z0-9]+", t) if w not in STOP and len(w) > 2 or w.isdigit()}


def overlap(expected: str, got: str) -> float:
    e = words(expected)
    return len(e & words(got)) / max(1, len(e))


def owner_ok(expected: str, who: str) -> bool:
    who = (who or "").lower()
    return expected.lower() in who or any(a in who for a in ALIASES.get(expected, []))


def deadline_ok(expected: str, item: dict) -> bool:
    if not expected:
        return True
    return overlap(expected, f"{item.get('when', '')} {item.get('what', '')}") >= 0.5


def check(notes: dict, expected: dict) -> dict:
    decisions = notes.get("decisions") or []
    actions = notes.get("action_items") or []
    dtext = [d.get("text", "") if isinstance(d, dict) else str(d) for d in decisions]
    found_d = []
    for d in expected.get("decisions", []):
        best = max((overlap(d, t) for t in dtext), default=0.0)
        found_d.append({"expected": d, "found": best >= 0.4, "best_overlap": round(best, 2)})
    used, found_a = set(), []
    for a in expected.get("action_items", []):
        hit = None
        for i, item in enumerate(actions):
            if i in used or not owner_ok(a["owner"], item.get("who", "")):
                continue
            if overlap(a["task"], item.get("what", "")) >= 0.3:
                hit = i
                break
        if hit is not None:
            used.add(hit)
        found_a.append({"expected": a, "found": hit is not None,
                        "deadline_ok": hit is not None and deadline_ok(a.get("deadline", ""), actions[hit]),
                        "got": actions[hit] if hit is not None else None})
    extra = [a for i, a in enumerate(actions) if i not in used]
    all_text = json.dumps(notes, ensure_ascii=False).lower().replace(",", "")
    facts = []
    for f in expected.get("facts", []):
        nums = [n.replace(",", "") for n in re.findall(r"\d[\d,]*", f)]
        facts.append({"fact": f, "found": all(n in all_text for n in nums) if nums else None})
    return {"decisions": found_d, "actions": found_a, "extra_actions": extra, "facts": facts}


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def run_one(d: Path, variant: str, writer) -> dict:
    from just_notes import pipeline
    from just_notes.live import Line
    from just_notes.settings import Settings
    from just_notes.store import Store

    truth = json.loads((d / "truth.json").read_text(encoding="utf-8"))
    res = json.loads((d / f"{variant}.mixed.result.json").read_text(encoding="utf-8"))
    lines = [Line(l["start"], l["end"], l["text"], l["lang"], l["speaker"]) for l in res["lines"]]
    settings = Settings(keep_audio="never")
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "notes.sqlite")
        note_id = store.add(truth["title"], status="transcribing")
        t0 = time.time()
        pipeline.finish_recording(store, note_id, read_wav(d / f"{variant}.wav"), lines, settings, writer)
        t1 = time.time()
        names = {label: person for label, person in res["map"].items()}  # the user names the speakers
        note = store.get(note_id)
        store.update(note_id, speakers={s: names.get(s, "") for s in (note["speakers"] or {})})
        pipeline.rewrite_notes(store, note_id, settings, writer)
        t2 = time.time()
        note = store.get(note_id)
        store.close()
    notes = note["notes"] or {}
    out = {"id": truth["id"], "variant": variant, "status": note["status"], "notes_model": note["notes_model"],
           "first_notes_sec": round(t1 - t0, 1), "named_notes_sec": round(t2 - t1, 1), "notes": notes,
           **check(notes, truth.get("expected", {}))}
    (d / f"{variant}.notes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def report(results: list) -> str:
    out = ["# Just Notes: notes from simulated meetings", "", f"Run {time.strftime('%Y-%m-%d %H:%M')}. "
           f"Notes model: {results[0]['notes_model'] if results else '?'}.", "",
           "| Meeting | Audio | Decisions found | Action items found | ...with right deadline | Numbers right | Extra action items | Time to write |",
           "|---|---|---|---|---|---|---|---|"]
    for r in results:
        d, a = r["decisions"], r["actions"]
        facts = [f for f in r["facts"] if f["found"] is not None]
        out.append(f"| {r['id']} | {r['variant']} | {sum(x['found'] for x in d)} / {len(d)} | {sum(x['found'] for x in a)} / {len(a)} | "
                   f"{sum(x['deadline_ok'] for x in a)} / {len(a)} | {sum(f['found'] for f in facts)} / {len(facts)} | "
                   f"{len(r['extra_actions'])} | {r['named_notes_sec']} s |")
    for r in results:
        n = r["notes"]
        out += ["", f"## {r['id']} ({r['variant']})", "", f"**Summary:** {n.get('summary', '')}", "", "**Decisions**"]
        out += [f"- {x.get('text', x) if isinstance(x, dict) else x}" for x in n.get("decisions") or []] or ["- (none)"]
        out += ["", "**Action items**"]
        out += [f"- {x.get('who', '')}: {x.get('what', '')} ({x.get('when', '') or 'no deadline'})" for x in n.get("action_items") or []] or ["- (none)"]
        missed = [x["expected"] for x in r["decisions"] if not x["found"]]
        missed_a = [f"{x['expected']['owner']}: {x['expected']['task']}" for x in r["actions"] if not x["found"]]
        if missed or missed_a:
            out += ["", "**Missed:** " + "; ".join(missed + missed_a)]
    return "\n".join(out) + "\n"


def main() -> int:
    from just_notes.pipeline import NotesWriter

    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--variant", nargs="+", default=["room"])
    ap.add_argument("--sim", type=Path, default=SIM)
    a = ap.parse_args()
    dirs = sorted(p for p in a.sim.iterdir() if (p / "truth.json").exists())
    if a.ids:
        dirs = [p for p in dirs if p.name in a.ids]
    writer = NotesWriter()
    results = []
    for d in dirs:
        for v in a.variant:
            r = run_one(d, v, writer)
            results.append(r)
            print(f"{r['id']:22} {v:5} {r['status']:11} decisions {sum(x['found'] for x in r['decisions'])}/{len(r['decisions'])} "
                  f"actions {sum(x['found'] for x in r['actions'])}/{len(r['actions'])} "
                  f"deadlines {sum(x['deadline_ok'] for x in r['actions'])}/{len(r['actions'])} "
                  f"extra {len(r['extra_actions'])} ({r['named_notes_sec']} s)", flush=True)
    (a.sim / "notes_report.md").write_text(report(results), encoding="utf-8")
    print(f"report: {a.sim / 'notes_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Score the meeting-notes runs (lab/notes_bench/run.py).

    PYTHONPATH=. .venv/bin/python lab/notes_bench/score.py checks          # counting only, fast
    PYTHONPATH=. .venv/bin/python lab/notes_bench/score.py judge [model] [single|chunked]   # adds the judge's verdicts (resumable)
    PYTHONPATH=. .venv/bin/python lab/notes_bench/score.py report          # results.json from both

Counting checks, per run:
- usable: the model gave notes in the required shape
- dashes, semicolons, filler phrases ("overall", "in summary", ...): the notes' style rules
- summary sentences (asked for two to four)
- times past the end of the meeting, and items whose time the model didn't give (found by matching)
- numbers in the notes that never come up in the transcript (said as digits or as words)

The judge (a local model, Qwen3.5-9B by default) answers two narrow questions, each item on its own:
- recall: for each action and decision in AMI's human-written summary, does a note say the same
  thing? "strict" looks only in the same list (actions or decisions), "any" in every note.
- faithfulness: for each note, read with the transcript lines around the time it points to:
  supported, contradicted (a lost or added "not", another person, number or date) or not found there.
Verdicts are saved next to each run (<meeting>.judge.json) so a stopped judge picks up where it was.
The judge is a model too: a sample of its verdicts gets checked by hand before the numbers are trusted.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from lab.jobs import Job, lab_dir
from lab.notes_bench.run import CANDIDATES, meetings_dir, model_file, out_dir

FILLER = re.compile(r"\b(overall|in summary|in conclusion|to summari[sz]e|it is worth noting|it's worth noting|notably|"
                    r"additionally|furthermore|moreover|delve|in essence)\b", re.IGNORECASE)
DASHES = re.compile(r"[—–]| - ")

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
             "tenth": 10, "eleventh": 11, "twelfth": 12, "twentieth": 20, "thirtieth": 30, "half": 0.5}
WORD_VALUE = {**{w: i for i, w in enumerate(_UNITS)}, **_TENS, **_ORDINALS, "hundred": 100, "thousand": 1000, "million": 1e6}


def numbers(text: str) -> set:
    """Every number said in the text, as digits ("12.5", "25%", "20th") or words ("twelve point five",
    "twenty five", "a hundred and fifty")."""
    found = {float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    words = re.findall(r"[a-z]+", text.lower())
    i = 0
    while i < len(words):
        everyday = words[i] in ("first", "second", "half") and not (i and words[i - 1] in WORD_VALUE)  # "first we..."
        if words[i] not in WORD_VALUE or everyday:
            i += 1
            continue
        total, current = 0.0, 0.0
        while i < len(words) and (words[i] in WORD_VALUE or words[i] == "and" and i + 1 < len(words) and words[i + 1] in WORD_VALUE):
            w = words[i]
            if w == "hundred":
                current = (current or 1) * 100
            elif w in ("thousand", "million"):
                total += (current or 1) * WORD_VALUE[w]
                current = 0
            elif w != "and":
                current += WORD_VALUE[w]
            i += 1
        value = total + current
        if i + 1 < len(words) and words[i] == "point" and words[i + 1] in WORD_VALUE and WORD_VALUE[words[i + 1]] < 10:
            value += WORD_VALUE[words[i + 1]] / 10
            i += 2
        found.add(float(value))
    return found


def note_texts(notes: dict) -> list:
    """(kind, index, text) for every note, actions written out as a sentence."""
    out = [("summary", 0, notes.get("summary", ""))]
    for kind in ("key_points", "decisions"):
        out += [(kind, i, n["text"]) for i, n in enumerate(notes.get(kind, []))]
    for i, a in enumerate(notes.get("action_items", [])):
        out.append(("action_items", i, action_sentence(a)))
    return out


def action_sentence(a: dict, roles: dict | None = None) -> str:
    who = a["who"].strip()
    if roles and who in roles:
        who = f"{who} ({roles[who]})"
    when = f", by {a['when'].strip()}" if a.get("when", "").strip() else ""
    return f"{who or 'Someone (not named)'}: {a['what'].strip()}{when}"


def seconds(at: str) -> int:
    m, s = at.split(":")
    return int(m) * 60 + int(s)


def checks(record: dict, meeting: dict) -> dict:
    if "notes" not in record:
        return {"usable": False, "error": record.get("error", "")}
    notes = record["notes"]
    texts = [t for _, _, t in note_texts(notes)]
    joined = "\n".join(texts)
    transcript_numbers = numbers(" ".join(t["text"] for t in meeting["turns"]))
    invented = sorted(n for n in numbers(joined) if n not in transcript_numbers)
    times = [n["at"] for k in ("key_points", "decisions", "action_items") for n in notes.get(k, [])]
    summary_sentences = len([s for s in re.split(r"(?<=[.!?])\s+", notes.get("summary", "").strip()) if s])
    return {
        "usable": True,
        "key_points": len(notes.get("key_points", [])), "decisions": len(notes.get("decisions", [])),
        "action_items": len(notes.get("action_items", [])), "summary_sentences": summary_sentences,
        "dashes": len(DASHES.findall(joined)), "semicolons": joined.count(";"),
        "filler": [m.group(0) for m in FILLER.finditer(joined)],
        "times_past_end": sum(1 for t in times if seconds(t) > meeting["duration_sec"] + 30),
        "times_found_by_matching": sum(1 for k in ("key_points", "decisions", "action_items") for n in notes.get(k, []) if n.get("at_found")),
        "items": len(times),
        "invented_numbers": invented,
    }


# ── The judge ──────────────────────────────────────────────────────────────────

GROUND = (
    "You check one meeting note against the transcript lines around the time it points to. "
    "Each line is \"[mm:ss] Speaker: words\". Answer in JSON. why: one short sentence. verdict: "
    "\"supported\" if these lines say what the note says (other words are fine), "
    "\"contradicted\" if these lines say something that conflicts with the note (a \"not\" lost or added, "
    "a different person, number, date or outcome), "
    "\"not_found\" if these lines don't say it either way."
)
MATCH = (
    "You compare meeting notes with a list a person wrote about the same meeting. You get one item from "
    "the person's list and numbered notes. Answer in JSON. why: one short sentence. match: the number of the "
    "note that says the same thing (the same task, or the same decision, in any words; who does it doesn't "
    "have to match), or 0 if no note does."
)
GROUND_SCHEMA = {"type": "object", "properties": {"why": {"type": "string", "maxLength": 200},
                                                  "verdict": {"enum": ["supported", "contradicted", "not_found"]}},
                 "required": ["why", "verdict"]}
MATCH_SCHEMA = {"type": "object", "properties": {"why": {"type": "string", "maxLength": 200}, "match": {"type": "integer"}},
                "required": ["why", "match"]}


class Judge:
    def __init__(self, name: str):
        from llama_cpp import LlamaGrammar

        from just_notes.notes.summarize import NotesModel

        self.name = name
        self.model = NotesModel(model_file(name), n_ctx=8192)
        self.grammars = {"ground": LlamaGrammar.from_json_schema(json.dumps(GROUND_SCHEMA), verbose=False),
                         "match": LlamaGrammar.from_json_schema(json.dumps(MATCH_SCHEMA), verbose=False)}

    def ask(self, kind: str, user: str) -> dict:
        system = GROUND if kind == "ground" else MATCH
        tokens = self.model.prompt(system, user)
        out = self.model.llm.create_completion(tokens, max_tokens=200, temperature=0.0, grammar=self.grammars[kind])
        return json.loads(out["choices"][0]["text"], strict=False)


def excerpt(meeting: dict, at: str, before: int = 120, after: int = 60) -> str:
    from just_notes.notes.summarize import format_transcript

    t = seconds(at)
    return format_transcript([x for x in meeting["turns"] if t - before <= x["start"] <= t + after])


def questions(record: dict, meeting: dict) -> list:
    """(key, kind, prompt, info) for everything the judge has to answer about one run."""
    notes, roles = record["notes"], meeting.get("roles", {})
    out = []
    for kind in ("key_points", "decisions", "action_items"):
        for i, n in enumerate(notes.get(kind, [])):
            text = action_sentence(n) if kind == "action_items" else n["text"]
            prompt = f"Note: {text}\n\nTranscript lines:\n{excerpt(meeting, n['at']) or '(no lines near this time)'}"
            out.append((f"ground|{kind}|{i}", "ground", prompt, {"kind": kind, "index": i}))
    every = [("action_items", action_sentence(a, roles)) for a in notes.get("action_items", [])] + \
            [("decisions", d["text"]) for d in notes.get("decisions", [])] + \
            [("key_points", k["text"]) for k in notes.get("key_points", [])]
    for ref_kind, note_kind in (("actions", "action_items"), ("decisions", "decisions")):
        same = [t for k, t in every if k == note_kind]
        for i, ref in enumerate(meeting["summary"].get(ref_kind, [])):
            for scope, pool in (("strict", same), ("any", [t for _, t in every])):
                listed = "\n".join(f"{j}. {t}" for j, t in enumerate(pool, 1)) or "(no notes)"
                out.append((f"match|{ref_kind}|{i}|{scope}", "match", f"Item: {ref}\n\nNotes:\n{listed}",
                            {"ref_kind": ref_kind, "index": i, "scope": scope, "pool": len(pool)}))
    return out


def run_judge(judge_name: str, approach: str = "*") -> None:
    runs = sorted(p for p in out_dir().glob(f"*/{approach}/*.json") if not p.name.startswith("_") and not p.name.endswith(".judge.json"))
    todo = []
    for path in runs:
        record = renormalized(json.loads(path.read_text(encoding="utf-8")))
        if "notes" not in record:
            continue
        meeting = json.loads((meetings_dir() / f"{record['meeting']}.json").read_text(encoding="utf-8"))
        verdict_file = path.with_name(path.stem + ".judge.json")
        done = json.loads(verdict_file.read_text(encoding="utf-8")) if verdict_file.exists() else {}
        for key, kind, prompt, info in questions(record, meeting):
            digest = hashlib.sha1(prompt.encode()).hexdigest()[:12]
            if done.get(key, {}).get("digest") != digest or done[key].get("judge") != judge_name:
                todo.append((verdict_file, key, kind, prompt, info, digest))
    job = Job("notes-judge", f"Judging meeting notes ({judge_name})", total=len(todo), unit="questions")
    judge = Judge(judge_name)
    cache: dict = {}
    for n, (verdict_file, key, kind, prompt, info, digest) in enumerate(todo, 1):
        answer = judge.ask(kind, prompt)
        verdicts = cache.setdefault(verdict_file, json.loads(verdict_file.read_text(encoding="utf-8")) if verdict_file.exists() else {})
        verdicts[key] = {**info, **answer, "digest": digest, "judge": judge_name}
        verdict_file.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
        job.update(done=n)
    job.finish()


def renormalized(record: dict) -> dict:
    """The notes read again from the model's own last answer with today's rules (summarize.normalize),
    so runs made while the rules changed are judged the same way."""
    from just_notes.notes.summarize import normalize, read_answer

    if "notes" not in record or not record.get("raw"):
        return record
    last = record["raw"][-1].split("----- again, held to the shape -----")[-1]
    data = read_answer(last)
    if data is None:
        return record
    meeting = json.loads((meetings_dir() / f"{record['meeting']}.json").read_text(encoding="utf-8"))
    return {**record, "notes": normalize(data, meeting["turns"])}


def report() -> dict:
    results = {}
    for path in sorted(out_dir().glob("*/*/*.json")):
        if path.name.startswith("_") or path.name.endswith(".judge.json"):
            continue
        record = renormalized(json.loads(path.read_text(encoding="utf-8")))
        meeting = json.loads((meetings_dir() / f"{record['meeting']}.json").read_text(encoding="utf-8"))
        row = {"meeting": record["meeting"], "minutes": round(meeting["duration_sec"] / 60, 1), **checks(record, meeting),
               "stats": record.get("stats"), "wall_sec": record.get("wall_sec")}
        verdict_file = path.with_name(path.stem + ".judge.json")
        if verdict_file.exists():
            row["judge"] = json.loads(verdict_file.read_text(encoding="utf-8"))
        results.setdefault(f"{record['model']}|{record['approach']}", []).append(row)
    processes = {}
    for p in out_dir().glob("*/*/_process.json"):
        processes[f"{p.parent.parent.name}|{p.parent.name}"] = json.loads(p.read_text(encoding="utf-8"))
    out = {"runs": results, "processes": processes,
           "model_files": {m: model_file(m).stat().st_size for m in CANDIDATES if model_file(m).exists()}}
    (lab_dir() / "notes_bench" / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "report"
    if what == "judge":
        run_judge(sys.argv[2] if len(sys.argv) > 2 else "Qwen3.5-9B", sys.argv[3] if len(sys.argv) > 3 else "*")
    else:
        report()
        print(f"Wrote {lab_dir() / 'notes_bench' / 'results.json'}")

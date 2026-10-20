# Hand check helper. The judge's "contradicted" calls (and a seeded sample of "supported" and "not_found") for one approach, with the
# note and the transcript lines the judge saw, for a hand check.
#     PYTHONPATH=. .venv/bin/python lab/notes_bench/apple/hand_check_dump.py chunked Apple-FM,Gemma4-E4B,Qwen3.5-9B > items.json
import json, random, sys
from lab.notes_bench.score import excerpt, renormalized, action_sentence, out_dir, meetings_dir
approach, models = sys.argv[1], sys.argv[2].split(",")
rows = []
for m in models:
    for p in sorted((out_dir() / m / approach).glob("*.judge.json")):
        rec = renormalized(json.loads(p.with_name(p.name.replace(".judge", "")).read_text()))
        meeting = json.loads((meetings_dir() / f"{rec['meeting']}.json").read_text())
        for key, v in json.loads(p.read_text()).items():
            if not key.startswith("ground|"): continue
            n = rec["notes"][v["kind"]][v["index"]]
            text = action_sentence(n) if v["kind"] == "action_items" else n["text"]
            rows.append({"id": f"{m}|{approach}|{rec['meeting']}|{key}", "verdict": v["verdict"], "why": v["why"],
                         "note": text, "at": n["at"], "lines": excerpt(meeting, n["at"])})
random.seed(1)
pick = [r for r in rows if r["verdict"] == "contradicted"]
for kind, k in (("supported", 15), ("not_found", 10)):
    pool = [r for r in rows if r["verdict"] == kind]
    pick += random.sample(pool, min(k, len(pool)))
print(json.dumps(pick, ensure_ascii=False, indent=1))

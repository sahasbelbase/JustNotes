# Table of every run in results.json: usable, judged notes, supported %, contradicted, not found, recall, seconds.
#     PYTHONPATH=. .venv/bin/python lab/notes_bench/score.py report && .venv/bin/python lab/notes_bench/apple/table.py

import json, sys
from pathlib import Path
r = json.loads((Path.home()/"Documents/JustNotes-lab/notes_bench/results.json").read_text())
for key, rows in sorted(r["runs"].items()):
    usable = sum(x["usable"] for x in rows)
    v = {"supported":0,"contradicted":0,"not_found":0}; rec = {"strict":0,"any":0}; refs = 0
    judged = 0
    for x in rows:
        j = x.get("judge")
        if not j: continue
        judged += 1
        for k, a in j.items():
            if k.startswith("ground|"): v[a["verdict"]] += 1
            elif k.startswith("match|"):
                rec[a["scope"]] += a["match"] > 0
                refs += a["scope"] == "any"
    n = sum(v.values())
    secs = [x["wall_sec"] for x in rows if x.get("wall_sec")]
    print(f"{key:28s} usable {usable}/{len(rows)} judged {judged} items {n} sup {v['supported']/n*100 if n else 0:.0f}% contra {v['contradicted']} nf {v['not_found']} recall any {rec['any']}/{refs} strict {rec['strict']}/{refs} sec/mtg {sum(secs)/len(secs) if secs else 0:.0f}")

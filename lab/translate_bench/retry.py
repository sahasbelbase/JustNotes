"""Which retry fixes a translation the "not" check flags? Temperature is 0, so the same prompt gives the
same answer: each retry changes one thing.

    PYTHONPATH=. .venv/bin/python lab/translate_bench/retry.py [--out DIR]

Runs v6.2 on pairs.jsonl the way the app does, then retries every flagged sentence with:
- warm: temperature 0.3, seed 7 (and seeds 1, 2, 3 to see how much luck is in it)
- keep: temperature 0, plus a system line telling it to keep every "not"
- keep+warm: both
A retry counts as a fix when the English then says "not" exactly when the Nepali does (gold label) and the
check no longer flags. Output: <out>/retry.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from just_notes.ai.local_model import MODEL_FILE, LocalModel, build_prompt, check_output
from just_notes.ai.negation import english_cues, flipped
from just_notes.paths import model_home
from lab.jobs import lab_dir

HERE = Path(__file__).resolve().parent
RETRIES = {
    "warm s7": dict(temperature=0.3, seed=7),
    "warm s1": dict(temperature=0.3, seed=1),
    "warm s2": dict(temperature=0.3, seed=2),
    "warm s3": dict(temperature=0.3, seed=3),
    "keep": dict(temperature=0.0, keep=True),
    "keep+warm s7": dict(temperature=0.3, seed=7, keep=True),
}


def translate(llm, text, temperature=0.0, seed=None, keep=False):
    """LocalModel.run's translate call, with the temperature, seed and system turn open to change."""
    n_in = len(llm.tokenize(text.encode("utf-8"), add_bos=False))
    prompt = build_prompt("translate", text, keep_not=keep)
    extra = {} if seed is None else {"seed": seed}
    out = llm.create_completion(prompt, max_tokens=min(512, int(1.6 * n_in) + 24), temperature=temperature,
                                repeat_penalty=1.1, stop=["<|im_end|>"], **extra)
    return out["choices"][0]["text"].strip().strip('"').strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(lab_dir() / "translate_bench"))
    a = p.parse_args()
    rows = [json.loads(x) for x in (HERE / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    model = LocalModel(model_home(f"local-ai/{MODEL_FILE}"))
    assert model.load()
    llm = model._llm
    translate(llm, rows[0]["text"])  # warm up the GPU so the first timing is fair

    results, first_secs = [], []
    for r in rows:
        t = time.perf_counter()
        english = translate(llm, r["text"])
        first_secs.append(time.perf_counter() - t)
        res = {**r, "english": english, "flags": flipped(r["text"], english),
               "polarity_kept": bool(english_cues(english)) == r["neg"], "retries": {}}
        if res["flags"]:
            for name, kw in RETRIES.items():
                t = time.perf_counter()
                again = translate(llm, r["text"], **kw)
                res["retries"][name] = {
                    "english": again, "secs": round(time.perf_counter() - t, 2),
                    "fixed": not flipped(r["text"], again) and bool(english_cues(again)) == r["neg"],
                    "still_flags": flipped(r["text"], again), "rejected": check_output("translate", r["text"], again),
                    "facts_missing": [f for f in r["facts"] if not re.search(f, again, re.IGNORECASE)]}
        results.append(res)

    flagged = [x for x in results if x["flags"]]
    summary = {
        "sentences": len(results), "flips": sum(not x["polarity_kept"] for x in results),
        "flagged": len(flagged), "false_alarms": sum(x["flags"] and x["polarity_kept"] for x in results),
        "missed_flips": sum(not x["flags"] and not x["polarity_kept"] for x in results),
        "first_pass_secs_per_sentence": round(sum(first_secs) / len(first_secs), 3),
        "retries": {name: {"fixed": sum(x["retries"][name]["fixed"] for x in flagged),
                           "fixed_with_all_facts": sum(x["retries"][name]["fixed"] and not x["retries"][name]["facts_missing"]
                                                       for x in flagged),
                           "secs_per_retry": round(sum(x["retries"][name]["secs"] for x in flagged) / max(1, len(flagged)), 3)}
                    for name in RETRIES},
    }
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "retry.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    for x in flagged:
        print(f"{x['id']} {x['text']}\n   first: {x['english']}")
        for name, rr in x["retries"].items():
            print(f"   {'FIX ' if rr['fixed'] else '    '}{name}: {rr['english']}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

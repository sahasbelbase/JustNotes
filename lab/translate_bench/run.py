"""Does Just Talk's translator (v6.2) keep "not", names, days and numbers when it turns Nepali into English?

    PYTHONPATH=. .venv/bin/python lab/translate_bench/run.py [--model FILE] [--out DIR]

pairs.jsonl: 40 minimal pairs, each sentence once as said and once negated, with the facts the English
must keep (regex alternatives, case-insensitive). Text in, so this measures the translator alone, not
speech recognition. Called the way Just Notes calls it (LocalModel.run("translate", ...)).

Per sentence:
- polarity kept: the English says "not" (negation.english_cues) exactly when the Nepali does (gold label)
- facts kept: every fact pattern is in the English
- check would flag: the rule-based check (Nepali says "not" per negation.nepali_cues, English doesn't, or
  the other way round) would warn. Measures whether that check catches the flips that happen.
- kept as said: the app's own check (LocalModel.run retries, then keeps the Nepali) gave up on it. These are
  counted apart, not as flips: the note shows the words as said, not a wrong meaning.
Output: <out>/<model>.json with every translation, so the misses can be read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from negation import english_cues, nepali_cues  # noqa: E402

from just_notes.ai.local_model import MODEL_FILE, LocalModel  # noqa: E402
from just_notes.paths import model_home  # noqa: E402
from lab.jobs import lab_dir  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_FILE, help="a gguf in the local-ai models folder")
    p.add_argument("--out", default=str(lab_dir() / "translate_bench"))
    p.add_argument("--chat", action="store_true",
                   help="use the model's own chat template (llama.cpp chat completion) instead of the Qwen prompt "
                        "LocalModel builds, for non-Qwen models such as Gemma")
    a = p.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (HERE / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    import just_notes.ai.local_model as lm

    home = model_home(f"local-ai/{a.model}")
    if a.model != MODEL_FILE:  # LocalModel loads MODEL_FILE (and checks its size) from the folder it is given
        lm.MODEL_FILE, lm.MODEL_SIZE = a.model, (home / "local-ai" / a.model).stat().st_size
    model = LocalModel(home)
    if a.chat:
        from llama_cpp import Llama

        llm = Llama(str(home / "local-ai" / a.model), n_ctx=2048, n_gpu_layers=-1, verbose=False)

        class Chat:
            def run(self, task, text):
                out = llm.create_chat_completion(
                    [{"role": "system", "content": lm.SYSTEM[task]}, {"role": "user", "content": text}],
                    temperature=0.0, max_tokens=256)
                return out["choices"][0]["message"]["content"].strip(), True, ""

        model = Chat()
    results = []
    t0 = time.perf_counter()
    for r in rows:
        t = time.perf_counter()
        english, ok, msg = model.run("translate", r["text"])
        secs = time.perf_counter() - t
        en_not = bool(english_cues(english))
        ne_not = bool(nepali_cues(r["text"]))
        missing = [f for f in r["facts"] if not re.search(f, english, re.IGNORECASE)]
        kept = not ok and english == r["text"]
        res = {**r, "english": english, "ok": ok, "msg": msg, "secs": round(secs, 2), "kept_as_said": kept,
               "polarity_kept": kept or en_not == r["neg"], "facts_missing": missing,
               "check_flags": ne_not != en_not, "english_cues": english_cues(english)}
        results.append(res)
        mark = "KEPT" if kept else "ok  " if res["polarity_kept"] and not missing else "MISS"
        print(f"{mark} {r['id']} {r['text']}  ->  {english}" + (f"  [missing {missing}]" if missing else ""), flush=True)

    flips = [x for x in results if not x["polarity_kept"]]
    summary = {
        "model": a.model, "sentences": len(results), "seconds": round(time.perf_counter() - t0, 1),
        "polarity_kept": sum(x["polarity_kept"] for x in results),
        "kept_as_said": sum(x["kept_as_said"] for x in results),
        "lost_not": sum(1 for x in flips if x["neg"]), "added_not": sum(1 for x in flips if not x["neg"]),
        "facts_all_kept": sum(not x["facts_missing"] for x in results if not x["kept_as_said"]),
        "flips_flagged_by_check": sum(x["check_flags"] for x in flips),
        "false_alarms": sum(x["check_flags"] for x in results if x["polarity_kept"] and not x["kept_as_said"]),
        "by_lang": {lang: {"n": sum(x["lang"] == lang for x in results),
                           "polarity_kept": sum(x["polarity_kept"] for x in results if x["lang"] == lang)}
                    for lang in sorted({x["lang"] for x in results})},
    }
    (out / f"{Path(a.model).stem}.json").write_text(json.dumps({"summary": summary, "results": results},
                                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

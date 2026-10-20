"""A fast, local checker for "does the transcript say what this note says?" (NLI: supported, contradicted or neither),
to test against the hand-checked judge calls before it replaces the slow judge.

    ~/Documents/JustTalk-local-ai/bake-venv/bin/python lab/notes_bench/nli.py <items.json> <out.json>

items.json: [{"id", "note", "lines"}], lines as the judge sees them (score.excerpt). The transcript lines are read in
overlapping windows that fit the model (it reads at most 512 tokens): the note counts as supported if any window
supports it, contradicted if none does and a window contradicts it.
"""

from __future__ import annotations

import json
import sys
import time

MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
WINDOW_TOKENS = 380


def windows(tok, lines: str, budget: int) -> list:
    """Consecutive transcript lines up to `budget` tokens, each window starting halfway into the last one."""
    rows = [l for l in lines.splitlines() if l.strip()]
    sizes = [len(tok(l, add_special_tokens=False)["input_ids"]) for l in rows]
    out, start = [], 0
    while start < len(rows):
        end, used = start, 0
        while end < len(rows) and (used + sizes[end] <= budget or end == start):
            used += sizes[end]
            end += 1
        out.append("\n".join(rows[start:end]))
        if end >= len(rows):
            break
        start = max(start + 1, (start + end) // 2)
    return out or [""]


def main(src: str, dst: str) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    items = json.load(open(src))
    out, started = [], time.time()
    for x in items:
        parts = windows(tok, x["lines"], WINDOW_TOKENS)
        batch = tok(parts, [x["note"]] * len(parts), truncation="only_first", max_length=512, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = model(**batch).logits.softmax(-1).cpu()
        entail = float(probs[:, labels["entailment"]].max())
        contra = float(probs[:, labels["contradiction"]].max())
        verdict = "supported" if entail >= 0.5 else "contradicted" if contra >= 0.5 else "not_found"
        out.append({"id": x["id"], "verdict": verdict, "entailment": round(entail, 3), "contradiction": round(contra, 3),
                    "windows": len(parts)})
    sec = time.time() - started
    json.dump({"model": MODEL, "device": device, "sec": round(sec, 2), "per_item_ms": round(sec / len(items) * 1000),
               "results": out}, open(dst, "w"), indent=1)
    print(f"{len(items)} notes in {sec:.1f} s ({sec / len(items) * 1000:.0f} ms each) on {device}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

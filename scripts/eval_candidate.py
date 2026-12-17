"""Evaluate a candidate fine-tuned model against the current model on a fixed held-out set.

Checks:
1. Negation preservation via ``just_notes.ai.negation.flipped`` and gold polarity.
2. List & format discipline via ``just_notes.ai.local_model.check_output`` and ``asks_for_list``.
3. Fact retention on held-out minimal pairs.

Writes ``eval_report.json`` and ``eval_report.md`` with ``manual_approval_required: true``
and ``auto_release: false`` — candidate models never auto-release.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from just_notes.ai.local_model import SYSTEM, asks_for_list, build_prompt, check_output  # noqa: E402
from just_notes.ai.negation import english_cues, flipped  # noqa: E402

DEFAULT_TEST_SET = REPO_ROOT / "lab" / "translate_bench" / "pairs.jsonl"

DEFAULT_FORMAT_CASES: List[Dict[str, Any]] = [
    {
        "id": "fmt-no-list-translate",
        "task": "translate",
        "lang": "ne",
        "neg": False,
        "text": "भोलि रिपोर्ट पठाउनु र बजेट जाँच गर्नु।",
        "facts": ["report", "budget"],
        "expect_list": False,
    },
    {
        "id": "fmt-no-list-cleanup",
        "task": "cleanup",
        "lang": "en",
        "neg": False,
        "text": "um so send the report to the team and check the budget before friday",
        "facts": ["report", "budget", "friday"],
        "expect_list": False,
    },
    {
        "id": "fmt-want-list-generate-en",
        "task": "generate",
        "lang": "en",
        "text": "make a list of steps: pull latest, run tests, review diff",
        "facts": ["pull", "test", "diff"],
        "expect_list": True,
    },
    {
        "id": "fmt-want-list-generate-ne",
        "task": "generate",
        "lang": "mixed",
        "text": "लिस्ट बनाऊ: login fix गर्ने, tests चलाउने, PR review गर्ने",
        "facts": ["login", "test"],
        "expect_list": True,
    },
]

_LIST_LINE_RE = re.compile(r"^(?:- |\* |\d+\. )", re.MULTILINE)


def load_held_out_items(test_set: Optional[Path] = None, include_format_cases: bool = True) -> List[Dict[str, Any]]:
    """Load the fixed held-out test set (never used in training)."""
    items: List[Dict[str, Any]] = []
    path = test_set or DEFAULT_TEST_SET
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                obj.setdefault("task", "translate")
                items.append(obj)
    if include_format_cases:
        existing_ids = {it.get("id") for it in items}
        for case in DEFAULT_FORMAT_CASES:
            if case["id"] not in existing_ids:
                items.append(dict(case))
    return items


def evaluate_item(item: Dict[str, Any], prediction: str) -> Dict[str, Any]:
    """Evaluate one model output for negation, list formatting, output sanity, and facts."""
    item_id = str(item.get("id") or "")
    task = str(item.get("task") or "translate").strip().lower()
    source = str(item.get("text") or item.get("source") or "").strip()
    output = (prediction or "").strip()

    format_issue = check_output(task, source, output)

    # Negation checks: translation tasks and any item carrying a gold polarity label
    check_neg = (task == "translate") or ("neg" in item and item["neg"] is not None)
    neg_flipped = flipped(source, output) if check_neg else False
    if "neg" in item and item["neg"] is not None:
        gold_neg = bool(item["neg"])
        pred_neg = bool(english_cues(output))
        polarity_ok = pred_neg == gold_neg
    else:
        polarity_ok = not neg_flipped

    # List discipline check
    list_lines = len(_LIST_LINE_RE.findall(output))
    expect_list = item.get("expect_list")
    if expect_list is True or (expect_list is None and task == "generate" and asks_for_list(source)):
        list_ok = list_lines >= 2
        list_issue = None if list_ok else "missing requested list"
    elif expect_list is False or (task in ("translate", "cleanup") and not asks_for_list(source)):
        list_ok = list_lines < 2
        list_issue = "made a list nobody asked for" if not list_ok else None
    else:
        list_ok = True
        list_issue = None

    # Fact retention check
    facts = [str(f) for f in (item.get("facts") or [])]
    missing_facts = [f for f in facts if not re.search(f, output, re.IGNORECASE)]
    facts_ok = len(missing_facts) == 0

    passed = (format_issue is None) and (not neg_flipped) and polarity_ok and list_ok and facts_ok

    return {
        "id": item_id,
        "task": task,
        "source": source,
        "output": output,
        "passed": passed,
        "format_issue": format_issue,
        "negation_checked": check_neg,
        "negation_flipped": neg_flipped,
        "polarity_ok": polarity_ok,
        "list_ok": list_ok,
        "list_issue": list_issue,
        "missing_facts": missing_facts,
    }


def summarize_results(model_name: str, item_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(item_results)
    passed = sum(1 for r in item_results if r["passed"])
    neg_items = [r for r in item_results if r["negation_checked"]]
    neg_flips = sum(1 for r in neg_items if r["negation_flipped"])
    pol_failures = sum(1 for r in neg_items if not r["polarity_ok"])
    list_violations = sum(1 for r in item_results if not r["list_ok"])
    format_failures = sum(1 for r in item_results if r["format_issue"] is not None)
    fact_failures = sum(1 for r in item_results if r["missing_facts"])

    return {
        "model": model_name,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "negation_checks": len(neg_items),
        "negation_flips": neg_flips,
        "polarity_failures": pol_failures,
        "polarity_accuracy": round((len(neg_items) - pol_failures) / len(neg_items), 4) if neg_items else 1.0,
        "list_violations": list_violations,
        "format_failures": format_failures,
        "fact_failures": fact_failures,
    }


def evaluate_models(
    current_predict: Callable[[Dict[str, Any]], str],
    candidate_predict: Callable[[Dict[str, Any]], str],
    test_items: Sequence[Dict[str, Any]],
    current_name: str = "current",
    candidate_name: str = "candidate",
) -> Dict[str, Any]:
    """Run held-out evaluation comparing current vs candidate model."""
    current_items = [evaluate_item(item, current_predict(item)) for item in test_items]
    candidate_items = [evaluate_item(item, candidate_predict(item)) for item in test_items]

    current_summary = summarize_results(current_name, current_items)
    candidate_summary = summarize_results(candidate_name, candidate_items)

    delta = {
        "pass_rate_delta": round(candidate_summary["pass_rate"] - current_summary["pass_rate"], 4),
        "negation_flips_delta": candidate_summary["negation_flips"] - current_summary["negation_flips"],
        "polarity_failures_delta": candidate_summary["polarity_failures"] - current_summary["polarity_failures"],
        "list_violations_delta": candidate_summary["list_violations"] - current_summary["list_violations"],
        "format_failures_delta": candidate_summary["format_failures"] - current_summary["format_failures"],
    }

    regression = (
        delta["pass_rate_delta"] < 0
        or delta["negation_flips_delta"] > 0
        or delta["polarity_failures_delta"] > 0
        or delta["list_violations_delta"] > 0
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manual_approval_required": True,
        "auto_release": False,
        "release_blocked_reason": "Candidate models require explicit human review and approval before release.",
        "held_out_count": len(test_items),
        "regression_detected": regression,
        "recommendation": "do_not_promote" if regression else "ready_for_human_review",
        "current": current_summary,
        "candidate": candidate_summary,
        "delta": delta,
        "details": {
            "current": current_items,
            "candidate": candidate_items,
        },
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Format the evaluation comparison into a human-reviewable Markdown score report."""
    cur = report["current"]
    cand = report["candidate"]
    delta = report["delta"]

    lines = [
        "# Candidate Model Held-Out Evaluation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Held-out items:** {report['held_out_count']}",
        f"- **Recommendation:** `{report['recommendation']}`",
        f"- **Manual approval required:** `{report['manual_approval_required']}`",
        f"- **Auto-release enabled:** `{report['auto_release']}`",
        "",
        "> **Human approval gate:** This candidate is NOT automatically released. "
        "Inspect the metrics and failure cases below before promoting or exporting a GGUF.",
        "",
        "## Score Comparison",
        "",
        "| Metric | Current (`{}`) | Candidate (`{}`) | Delta |".format(cur["model"], cand["model"]),
        "|---|---:|---:|---:|",
        f"| Pass rate | {cur['pass_rate']:.1%} ({cur['passed']}/{cur['total']}) | "
        f"{cand['pass_rate']:.1%} ({cand['passed']}/{cand['total']}) | {delta['pass_rate_delta']:+.1%} |",
        f"| Negation flips (`negation.flipped`) | {cur['negation_flips']} | {cand['negation_flips']} | {delta['negation_flips_delta']:+d} |",
        f"| Polarity accuracy | {cur['polarity_accuracy']:.1%} | {cand['polarity_accuracy']:.1%} | "
        f"{cand['polarity_accuracy'] - cur['polarity_accuracy']:+.1%} |",
        f"| List/format violations | {cur['list_violations']} | {cand['list_violations']} | {delta['list_violations_delta']:+d} |",
        f"| Sanity/format failures | {cur['format_failures']} | {cand['format_failures']} | {delta['format_failures_delta']:+d} |",
        f"| Missing facts | {cur['fact_failures']} | {cand['fact_failures']} | "
        f"{cand['fact_failures'] - cur['fact_failures']:+d} |",
        "",
    ]

    failures = [c for c in report["details"]["candidate"] if not c["passed"]]
    lines.append(f"## Candidate Failures ({len(failures)})")
    lines.append("")
    if not failures:
        lines.append("No candidate failures on the held-out set.")
    else:
        lines.append("| ID | Task | Issues | Output |")
        lines.append("|---|---|---|---|")
        for f in failures[:50]:
            issues = []
            if f["format_issue"]:
                issues.append(f["format_issue"])
            if f["negation_flipped"]:
                issues.append("negation_flipped")
            if not f["polarity_ok"]:
                issues.append("polarity_mismatch")
            if f["list_issue"]:
                issues.append(f["list_issue"])
            if f["missing_facts"]:
                issues.append("missing_facts:" + ",".join(f["missing_facts"]))
            safe_out = f["output"].replace("\n", " ").replace("|", "\\|")[:140]
            lines.append(f"| `{f['id']}` | `{f['task']}` | {', '.join(issues)} | {safe_out} |")

    lines.append("")
    return "\n".join(lines)


def write_reports(report: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Write eval_report.json and eval_report.md to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def _load_predictions_map(path: Path) -> Dict[str, str]:
    preds: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        key = str(obj.get("id") or obj.get("text") or obj.get("source") or "").strip()
        val = str(obj.get("output") or obj.get("english") or obj.get("prediction") or "")
        if key:
            preds[key] = val
    return preds


def _make_predictor(
    spec: Optional[str],
    preds_path: Optional[Path],
    base_model: str,
    hf_token: str,
) -> Callable[[Dict[str, Any]], str]:
    if preds_path is not None:
        mapping = _load_predictions_map(preds_path)
        return lambda item: mapping.get(str(item.get("id") or ""), mapping.get(str(item.get("text") or ""), ""))

    if not spec:
        raise ValueError("Either a model spec (--current / --candidate) or predictions JSONL must be provided.")

    spec_path = Path(spec)
    if spec_path.suffix == ".gguf" and spec_path.exists():
        from llama_cpp import Llama

        llm = Llama(str(spec_path), n_ctx=2048, n_gpu_layers=-1, verbose=False)

        def _run_gguf(item: Dict[str, Any]) -> str:
            task = str(item.get("task") or "translate")
            text = str(item.get("text") or item.get("source") or "")
            prompt = build_prompt(task, text)
            res = llm.create_completion(prompt, max_tokens=256, temperature=0.0, repeat_penalty=1.1, stop=["<|im_end|>"])
            return res["choices"][0]["text"].strip().strip('"').strip()

        return _run_gguf

    # Transformers (+ optional PEFT LoRA adapter)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = hf_token or None
    is_adapter = (spec_path / "adapter_config.json").exists()
    if not is_adapter and "/" in spec and not spec_path.exists():
        try:
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo_id=spec, filename="adapter_config.json", token=token)
            is_adapter = True
        except Exception:
            is_adapter = False

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    if is_adapter:
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(base_model, token=token)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            token=token,
        )
        model = PeftModel.from_pretrained(base, spec, token=token)
    else:
        tokenizer = AutoTokenizer.from_pretrained(spec, token=token)
        model = AutoModelForCausalLM.from_pretrained(
            spec,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            token=token,
        )
    model.eval()

    def _run_hf(item: Dict[str, Any]) -> str:
        task = str(item.get("task") or "translate")
        if task not in SYSTEM:
            task = "translate"
        text = str(item.get("text") or item.get("source") or "")
        prompt = build_prompt(task, text)
        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            )
        gen = out_ids[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(gen, skip_special_tokens=True).strip().strip('"').strip()

    return _run_hf


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate candidate model vs current model on held-out test set.")
    p.add_argument("--current", default="", help="Current model path/HF repo/GGUF.")
    p.add_argument("--candidate", default="", help="Candidate model/LoRA path or HF repo.")
    p.add_argument("--current-preds", type=Path, default=None, help="Precomputed current predictions JSONL.")
    p.add_argument("--candidate-preds", type=Path, default=None, help="Precomputed candidate predictions JSONL.")
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B", help="Base HF model for LoRA adapters.")
    p.add_argument("--test-set", type=Path, default=DEFAULT_TEST_SET, help="Fixed held-out JSONL path.")
    p.add_argument("--no-format-cases", action="store_true", help="Do not append built-in list/format held-out cases.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eval_out", help="Output directory for reports.")
    p.add_argument("--fail-on-regression", action="store_true", help="Exit non-zero if candidate regresses vs current.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    test_items = load_held_out_items(args.test_set, include_format_cases=not args.no_format_cases)
    if not test_items:
        raise SystemExit(f"No held-out test items found at {args.test_set}")

    cur_pred = _make_predictor(args.current, args.current_preds, args.base_model, hf_token)
    cand_pred = _make_predictor(args.candidate, args.candidate_preds, args.base_model, hf_token)

    report = evaluate_models(
        cur_pred,
        cand_pred,
        test_items,
        current_name=args.current or str(args.current_preds or "current"),
        candidate_name=args.candidate or str(args.candidate_preds or "candidate"),
    )
    json_path, md_path = write_reports(report, args.out_dir)
    print(f"Wrote {json_path} and {md_path}")
    print(json.dumps({k: report[k] for k in ("recommendation", "manual_approval_required", "auto_release", "delta")}, indent=2))
    if args.fail_on_regression and report["regression_detected"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the monthly Kaggle LoRA training pipeline, gating, held-out eval, and reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from just_notes.ai import local_model  # noqa: E402
from kaggle import train_lora  # noqa: E402
from scripts import eval_candidate  # noqa: E402


def _make_eligible_rows(count: int, prefix: str = "item") -> list[dict]:
    return [
        {
            "id": f"{prefix}-{i}",
            "task": "translate",
            "source": f"म भोलि बैठकमा जान्छु {i}।",
            "target": f"I will go to the meeting tomorrow {i}.",
            "consented": True,
            "redacted": True,
        }
        for i in range(count)
    ]


def test_filter_enforces_consent_redaction_and_held_out_exclusion():
    rows = [
        {"id": "ok-1", "source": "राम भोलि आउँछ।", "target": "Ram comes tomorrow.", "consented": True, "redacted": True},
        {"id": "no-consent", "source": "स", "target": "a", "consented": False, "redacted": True},
        {"id": "no-redacted", "source": "स", "target": "a", "consented": True, "redacted": False},
        {"id": "missing-flags", "source": "स", "target": "a"},
        {"id": "deleted", "source": "स", "target": "a", "consented": True, "redacted": True, "deleted": True},
        {"id": "test-split", "source": "स", "target": "a", "consented": True, "redacted": True, "split": "test"},
        {"id": "held-out-leak", "source": "उहाँले बजेट माग्नुभएको छैन।", "target": "He hasn't asked for the budget.", "consented": True, "redacted": True},
        {"id": "dup-1", "source": "राम भोलि आउँछ।", "target": "Ram comes tomorrow.", "consented": True, "redacted": True},
    ]
    held_out = {"उहाँले बजेट माग्नुभएको छैन।"}
    filtered = train_lora.filter_consented_redacted(rows, held_out_texts=held_out)
    assert [r["id"] for r in filtered] == ["ok-1"]


def test_sample_threshold_gating_respects_min_samples_and_seen_ids(tmp_path, monkeypatch):
    rows_199 = _make_eligible_rows(199)
    gate_low = train_lora.check_sample_threshold(rows_199, min_new_samples=200)
    assert gate_low["should_train"] is False
    assert gate_low["new_samples"] == 199

    rows_200 = _make_eligible_rows(200)
    gate_ok = train_lora.check_sample_threshold(rows_200, min_new_samples=200)
    assert gate_ok["should_train"] is True
    assert gate_ok["new_samples"] == 200

    # If 50 of the 200 were already trained previously, only 150 are new -> skip cleanly
    seen = {f"item-{i}" for i in range(50)}
    gate_seen = train_lora.check_sample_threshold(rows_200, seen_ids=seen, min_new_samples=200)
    assert gate_seen["should_train"] is False
    assert gate_seen["new_samples"] == 150
    assert gate_seen["total_eligible"] == 200

    # Verify --check-only writes GITHUB_OUTPUT cleanly via mocked HF fetch
    gh_out = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setattr(train_lora, "fetch_hf_dataset_rows", lambda repo, tok: rows_199)
    monkeypatch.setattr(train_lora, "fetch_seen_ids_from_candidate_repo", lambda repo, tok: set())

    rc = train_lora.main(["--check-only", "--hf-token", "hf_dummy", "--min-new-samples", "200"])
    assert rc == 0
    out_text = gh_out.read_text(encoding="utf-8")
    assert "should_train=false" in out_text
    assert "new_samples=199" in out_text


def test_prompt_and_masking_match_local_model():
    assert train_lora.SYSTEM == local_model.SYSTEM
    assert train_lora.build_prompt_prefix("translate", "नमस्ते") == local_model.build_prompt("translate", "नमस्ते")

    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    sample = {"task": "translate", "source": "नमस्ते", "target": "Hello."}
    tok = train_lora.tokenize_with_prompt_mask(sample, _FakeTokenizer(), max_seq_len=2048)
    prompt, completion = train_lora.format_training_text(sample)
    assert len(tok["input_ids"]) == len(prompt) + len(completion)
    assert all(x == -100 for x in tok["labels"][: len(prompt)])
    assert tok["labels"][len(prompt) :] == [ord(c) for c in completion]


def test_eval_catches_negation_flips_and_list_format_errors():
    # Negation lost in Nepali -> English translation
    flip_item = {"id": "n1", "task": "translate", "neg": True, "text": "उहाँले बजेट माग्नुभएको छैन।", "facts": ["budget"]}
    res_flip = eval_candidate.evaluate_item(flip_item, "He has asked for the budget.")
    assert res_flip["negation_flipped"] is True
    assert res_flip["polarity_ok"] is False
    assert res_flip["passed"] is False

    # Negation added when source is affirmative
    add_item = {"id": "n2", "task": "translate", "neg": False, "text": "उहाँले बजेट माग्नुभएको छ।", "facts": ["budget"]}
    res_add = eval_candidate.evaluate_item(add_item, "He has not asked for the budget.")
    assert res_add["negation_flipped"] is True
    assert res_add["passed"] is False

    # Unasked list in translate/cleanup
    no_list_item = {"id": "l1", "task": "cleanup", "neg": False, "text": "send the report and check budget", "expect_list": False}
    res_unasked = eval_candidate.evaluate_item(no_list_item, "- send the report\n- check budget")
    assert res_unasked["list_ok"] is False
    assert res_unasked["list_issue"] == "made a list nobody asked for"
    assert res_unasked["passed"] is False

    # Requested list in generate must actually output a list
    want_list_item = {"id": "l2", "task": "generate", "text": "make a list of steps: pull, test", "expect_list": True}
    res_missing_list = eval_candidate.evaluate_item(want_list_item, "Pull the code and run tests.")
    assert res_missing_list["list_ok"] is False
    assert res_missing_list["list_issue"] == "missing requested list"

    res_good_list = eval_candidate.evaluate_item(want_list_item, "- Pull latest\n- Run tests")
    assert res_good_list["list_ok"] is True
    assert res_good_list["passed"] is True


def test_eval_comparison_and_report_require_manual_approval(tmp_path):
    items = [
        {"id": "p1", "task": "translate", "neg": True, "text": "उहाँले बजेट माग्नुभएको छैन।", "facts": ["budget"]},
        {"id": "p2", "task": "translate", "neg": False, "text": "उहाँले बजेट माग्नुभएको छ।", "facts": ["budget"]},
        {"id": "p3", "task": "cleanup", "neg": False, "text": "send the report and check the budget", "facts": ["report", "budget"], "expect_list": False},
        {"id": "p4", "task": "generate", "text": "make a list: pull code, run tests", "facts": ["pull", "test"], "expect_list": True},
    ]
    current_preds = {
        "p1": "He has asked for the budget.",  # negation flip
        "p2": "He has asked for the budget.",
        "p3": "- Send the report\n- Check the budget",  # unasked list
        "p4": "- Pull code\n- Run tests",
    }
    candidate_preds = {
        "p1": "He hasn't asked for the budget.",
        "p2": "He has asked for the budget.",
        "p3": "Send the report and check the budget.",
        "p4": "- Pull code\n- Run tests",
    }

    test_jsonl = tmp_path / "held_out.jsonl"
    test_jsonl.write_text("\n".join(json.dumps(x) for x in items), encoding="utf-8")
    cur_jsonl = tmp_path / "current_preds.jsonl"
    cur_jsonl.write_text("\n".join(json.dumps({"id": k, "output": v}) for k, v in current_preds.items()), encoding="utf-8")
    cand_jsonl = tmp_path / "candidate_preds.jsonl"
    cand_jsonl.write_text("\n".join(json.dumps({"id": k, "output": v}) for k, v in candidate_preds.items()), encoding="utf-8")

    out_dir = tmp_path / "reports"
    rc = eval_candidate.main(
        [
            "--test-set",
            str(test_jsonl),
            "--no-format-cases",
            "--current-preds",
            str(cur_jsonl),
            "--candidate-preds",
            str(cand_jsonl),
            "--out-dir",
            str(out_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 0

    json_report = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    md_report = (out_dir / "eval_report.md").read_text(encoding="utf-8")

    assert json_report["manual_approval_required"] is True
    assert json_report["auto_release"] is False
    assert json_report["regression_detected"] is False
    assert json_report["recommendation"] == "ready_for_human_review"
    assert json_report["current"]["negation_flips"] == 1
    assert json_report["current"]["list_violations"] == 1
    assert json_report["candidate"]["negation_flips"] == 0
    assert json_report["candidate"]["list_violations"] == 0
    assert json_report["candidate"]["pass_rate"] == 1.0
    assert "Manual approval required" in md_report
    assert "NOT automatically released" in md_report


def test_eval_detects_regression_when_candidate_flips_negation():
    items = [{"id": "p1", "task": "translate", "neg": True, "text": "उहाँले बजेट माग्नुभएको छैन।", "facts": ["budget"]}]
    report = eval_candidate.evaluate_models(
        lambda _: "He hasn't asked for the budget.",
        lambda _: "He has asked for the budget.",
        items,
    )
    assert report["regression_detected"] is True
    assert report["recommendation"] == "do_not_promote"
    assert report["manual_approval_required"] is True
    assert report["auto_release"] is False


def test_default_held_out_pairs_and_workflow_integrity():
    held_out = eval_candidate.load_held_out_items()
    assert len(held_out) >= 84  # 80 pairs in lab/translate_bench/pairs.jsonl + 4 format cases

    wf = (REPO_ROOT / ".github" / "workflows" / "train-candidate.yml").read_text(encoding="utf-8")
    assert "cron: '0 3 1 * *'" in wf
    assert "workflow_dispatch" in wf
    assert "MIN_NEW_SAMPLES" in wf
    assert "secrets.HF_TOKEN" in wf
    assert "secrets.KAGGLE_USERNAME" in wf
    assert "secrets.KAGGLE_KEY" in wf
    assert "actions/upload-artifact" in wf
    assert "gh release" not in wf

    # Voice server metadata remains untouched for kaggle_controller.py
    voice_meta = json.loads((REPO_ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert voice_meta["id"] == "sahasbelbase/justnotes-voice-server"
    assert voice_meta["code_file"] == "server.py"

    lora_meta = train_lora.build_lora_kernel_metadata("sahasbelbase")
    assert lora_meta["id"] == "sahasbelbase/justnotes-qwen3-lora-train"
    assert lora_meta["code_file"] == "train_lora.py"
    assert lora_meta["is_private"] is True
    assert lora_meta["enable_gpu"] is True

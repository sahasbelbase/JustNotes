"""Kaggle LoRA fine-tuning and HF sample-threshold gating for Just Notes.

Runs on Kaggle GPU (transformers + peft, since Kaggle cannot run Apple MLX) and
can also run `--check-only` in CI with only stdlib/httpx to gate monthly runs
on whether enough new consented, redacted samples have arrived.

Privacy & safety invariants:
- Only rows with ``consented is True`` and ``redacted is True`` are ever used.
- Held-out evaluation sentences are strictly excluded from training data.
- Trained candidate weights are pushed only to a private HF candidate repo
  and are NEVER auto-released.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_DATASET_REPO = os.environ.get("JUSTNOTES_HF_DATASET", "SahasBelbase/justnotes-contributions")
DEFAULT_CANDIDATE_REPO = os.environ.get("JUSTNOTES_HF_CANDIDATE_REPO", "SahasBelbase/justtalk-qwen3-1.7b-candidate")
DEFAULT_MIN_NEW_SAMPLES = 200
DEFAULT_MAX_SEQ_LEN = 1024

# Must stay identical to just_notes.ai.local_model.SYSTEM so the fine-tune matches inference KV-cache prefixes.
SYSTEM = {
    "translate": "Translate this Nepali or Nepali-English dictation into fluent English. Keep every detail. Output only the translation.",
    "cleanup": "Clean up this dictation: fix punctuation, capitalisation and grammar, drop filler words, keep the meaning and every detail. Output only the cleaned text.",
    "generate": (
        "Execute this spoken instruction directly and produce the final, polished content. "
        "If a list is requested, format as clean bullet points. "
        "Do not include conversational preamble or filler. Output only the requested text."
    ),
    "edit": (
        "Edit the selected text according to the user's spoken instruction. "
        "Fix grammar, punctuation, and wording. Preserve the core meaning. "
        "Output only the edited text."
    ),
}

ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
IM_END = "<|im_end|>"

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_SOURCE_KEYS = ("source", "text", "input", "prompt", "transcript")
_TARGET_KEYS = ("target", "output", "english", "translation", "cleaned", "completion")


def _first_nonempty(row: Dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_from_messages(row: Dict[str, Any]) -> Tuple[str, str, str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return "", "", ""
    system_msg, user_msg, assistant_msg = "", "", ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if role == "system" and content:
            system_msg = content
        elif role == "user" and content:
            user_msg = content
        elif role == "assistant" and content:
            assistant_msg = content
    return system_msg, user_msg, assistant_msg


def normalize_sample(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize a dataset row into {id, task, source, target, speaker_context, system}.

    Returns None if the row does not contain valid source and target text.
    """
    if not isinstance(row, dict):
        return None
    task = str(row.get("task") or "translate").strip().lower()
    if task not in SYSTEM:
        task = "translate"

    sys_from_msg, msg_src, msg_tgt = _extract_from_messages(row)
    source = _first_nonempty(row, _SOURCE_KEYS) or msg_src
    target = _first_nonempty(row, _TARGET_KEYS) or msg_tgt
    if not source or not target:
        return None

    speaker_context = str(row.get("speaker_context") or "").strip()
    system = str(row.get("system") or sys_from_msg or "").strip()
    raw_id = row.get("id") or row.get("item_id")
    if raw_id is not None and str(raw_id).strip():
        sample_id = str(raw_id).strip()
    else:
        digest = hashlib.sha256(f"{task}\n{source}\n{target}".encode("utf-8")).hexdigest()[:16]
        sample_id = f"sha256:{digest}"

    return {
        "id": sample_id,
        "task": task,
        "source": source,
        "target": target,
        "speaker_context": speaker_context,
        "system": system,
    }


def is_consented_and_redacted(row: Dict[str, Any]) -> bool:
    """Strictly require explicit user consent and PII redaction, never test/deleted items."""
    if not isinstance(row, dict):
        return False
    if row.get("consented") is not True:
        return False
    if row.get("redacted") is not True:
        return False
    if row.get("deleted") is True or row.get("excluded") is True or row.get("held_out") is True:
        return False
    split = str(row.get("split") or "").strip().lower()
    if split in {"test", "eval", "held_out", "heldout"}:
        return False
    return True


def filter_consented_redacted(
    rows: Iterable[Dict[str, Any]],
    held_out_texts: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Keep only consented, redacted, non-held-out, deduplicated training samples."""
    blocked = {t.strip() for t in (held_out_texts or set()) if isinstance(t, str) and t.strip()}
    seen_fingerprints: Set[Tuple[str, str, str]] = set()
    kept: List[Dict[str, Any]] = []

    for row in rows:
        if not is_consented_and_redacted(row):
            continue
        norm = normalize_sample(row)
        if norm is None:
            continue
        if norm["source"] in blocked:
            continue
        fp = (norm["task"], norm["source"], norm["target"])
        if fp in seen_fingerprints:
            continue
        seen_fingerprints.add(fp)
        kept.append(norm)
    return kept


def check_sample_threshold(
    eligible_rows: Sequence[Dict[str, Any]],
    seen_ids: Optional[Set[str]] = None,
    min_new_samples: int = DEFAULT_MIN_NEW_SAMPLES,
) -> Dict[str, Any]:
    """Check whether enough new consented & redacted samples exist to trigger training."""
    already_seen = seen_ids or set()
    new_rows = [r for r in eligible_rows if r["id"] not in already_seen]
    new_count = len(new_rows)
    total_eligible = len(eligible_rows)
    should_train = new_count >= max(1, int(min_new_samples))
    return {
        "should_train": should_train,
        "new_samples": new_count,
        "total_eligible": total_eligible,
        "min_new_samples": int(min_new_samples),
        "new_rows": new_rows,
    }


def build_prompt_prefix(
    task: str,
    source: str,
    speaker_context: str = "",
    system_override: str = "",
) -> str:
    """Build the Qwen3 no-think prompt prefix matching just_notes.ai.local_model.build_prompt."""
    base_sys = system_override or SYSTEM[task]
    system = base_sys + (f"\n{speaker_context}" if speaker_context else "")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{source}<|im_end|>\n"
        f"{ASSISTANT_PREFIX}"
    )


def format_training_text(sample: Dict[str, Any]) -> Tuple[str, str]:
    """Return (prompt_prefix, target_with_eos) for assistant-only loss masking."""
    prompt = build_prompt_prefix(
        task=sample.get("task", "translate"),
        source=sample["source"],
        speaker_context=sample.get("speaker_context", ""),
        system_override=sample.get("system", ""),
    )
    completion = f"{sample['target'].strip()}{IM_END}\n"
    return prompt, completion


def tokenize_with_prompt_mask(
    sample: Dict[str, Any],
    tokenizer: Any,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> Dict[str, List[int]]:
    """Tokenize a sample with labels=-100 on all prompt tokens (MLX mask_prompt=true equivalent)."""
    prompt, completion = format_training_text(sample)
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(completion, add_special_tokens=False))

    input_ids = (prompt_ids + completion_ids)[:max_seq_len]
    masked_len = min(len(prompt_ids), len(input_ids))
    labels = ([-100] * masked_len) + input_ids[masked_len:]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def load_held_out_texts(paths: Sequence[Path]) -> Set[str]:
    """Load source texts from held-out JSONL files so they never enter training."""
    texts: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            src = _first_nonempty(obj, _SOURCE_KEYS)
            if src:
                texts.add(src)
    return texts


def parse_jsonl_text(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _http_get_json(url: str, token: str = "") -> Any:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str, token: str = "") -> str:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


def fetch_hf_dataset_rows(dataset_repo: str, hf_token: str) -> List[Dict[str, Any]]:
    """Fetch JSONL contribution rows from a private HF dataset repo via Hub HTTP API."""
    if not hf_token:
        raise ValueError("HF_TOKEN is required to read the private contribution dataset.")
    tree_url = f"https://huggingface.co/api/datasets/{dataset_repo}/tree/main?recursive=true"
    entries = _http_get_json(tree_url, token=hf_token)
    rows: List[Dict[str, Any]] = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        rel_path = str(entry.get("path") or "")
        if not rel_path.endswith(".jsonl"):
            continue
        lower = rel_path.lower()
        if any(tok in lower for tok in ("test", "eval", "held_out", "heldout")):
            continue
        raw_url = f"https://huggingface.co/datasets/{dataset_repo}/resolve/main/{urllib.parse.quote(rel_path, safe='/')}"
        rows.extend(parse_jsonl_text(_http_get_text(raw_url, token=hf_token)))
    return rows


def fetch_seen_ids_from_candidate_repo(candidate_repo: str, hf_token: str) -> Set[str]:
    """Read previously trained sample IDs from training_manifest.json if it exists."""
    if not candidate_repo or not hf_token:
        return set()
    url = f"https://huggingface.co/{candidate_repo}/resolve/main/training_manifest.json"
    try:
        manifest = _http_get_json(url, token=hf_token)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            return set()
        raise
    except Exception:
        return set()
    ids = manifest.get("seen_ids") or []
    return {str(x) for x in ids if str(x).strip()}


def build_lora_kernel_metadata(
    kaggle_username: str,
    kernel_slug: str = "justnotes-qwen3-lora-train",
    code_file: str = "train_lora.py",
) -> Dict[str, Any]:
    """Build Kaggle kernel metadata for LoRA training without altering kaggle/kernel-metadata.json."""
    return {
        "id": f"{kaggle_username}/{kernel_slug}",
        "title": kernel_slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def _resolve_hf_token(cli_token: str = "") -> str:
    if cli_token:
        return cli_token.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return str(UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""


def _write_github_outputs(summary: Dict[str, Any]) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        fh.write(f"should_train={'true' if summary['should_train'] else 'false'}\n")
        fh.write(f"new_samples={summary['new_samples']}\n")
        fh.write(f"total_eligible={summary['total_eligible']}\n")


def run_check_only(
    dataset_repo: str,
    candidate_repo: str,
    hf_token: str,
    min_new_samples: int,
    local_jsonl: Optional[Path] = None,
    held_out_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Run the sample-threshold gate without requiring GPU/ML dependencies."""
    held_out = load_held_out_texts(held_out_paths)
    if local_jsonl is not None:
        raw_rows = parse_jsonl_text(local_jsonl.read_text(encoding="utf-8"))
        seen_ids: Set[str] = set()
    else:
        raw_rows = fetch_hf_dataset_rows(dataset_repo, hf_token)
        seen_ids = fetch_seen_ids_from_candidate_repo(candidate_repo, hf_token)

    eligible = filter_consented_redacted(raw_rows, held_out_texts=held_out)
    unpaired_consented = sum(
        1
        for r in raw_rows
        if is_consented_and_redacted(r) and _first_nonempty(r, _SOURCE_KEYS) and not _first_nonempty(r, _TARGET_KEYS)
        and not _extract_from_messages(r)[2]
    )
    gate = check_sample_threshold(eligible, seen_ids=seen_ids, min_new_samples=min_new_samples)
    result = {
        "dataset_repo": dataset_repo,
        "candidate_repo": candidate_repo,
        "raw_rows": len(raw_rows),
        "total_eligible": gate["total_eligible"],
        "unpaired_consented_redacted": unpaired_consented,
        "new_samples": gate["new_samples"],
        "min_new_samples": gate["min_new_samples"],
        "should_train": gate["should_train"],
    }
    _write_github_outputs(result)
    return result


def _ensure_kaggle_ml_packages() -> None:
    needed = ["transformers", "peft", "datasets", "accelerate", "huggingface_hub"]
    missing = []
    for pkg in needed:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"--> Installing training dependencies: {', '.join(missing)}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Pull consented/redacted data, fine-tune Qwen3-1.7B with LoRA, and push to private HF repo."""
    hf_token = _resolve_hf_token(args.hf_token)
    if not hf_token and args.local_jsonl is None:
        raise SystemExit("HF_TOKEN is required to pull dataset and push candidate model.")

    held_out_paths = [Path(p) for p in (args.held_out or [])]
    default_pairs = Path(__file__).resolve().parent.parent / "lab" / "translate_bench" / "pairs.jsonl"
    if default_pairs.exists() and default_pairs not in held_out_paths:
        held_out_paths.append(default_pairs)
    held_out_texts = load_held_out_texts(held_out_paths)

    if args.local_jsonl is not None:
        raw_rows = parse_jsonl_text(Path(args.local_jsonl).read_text(encoding="utf-8"))
        seen_ids: Set[str] = set()
    else:
        raw_rows = fetch_hf_dataset_rows(args.dataset_repo, hf_token)
        seen_ids = set() if args.force else fetch_seen_ids_from_candidate_repo(args.candidate_repo, hf_token)

    eligible = filter_consented_redacted(raw_rows, held_out_texts=held_out_texts)
    gate = check_sample_threshold(eligible, seen_ids=seen_ids, min_new_samples=args.min_new_samples)
    if not gate["should_train"] and not args.force:
        print(
            f"Skipping training: only {gate['new_samples']} new consented & redacted samples "
            f"(minimum required: {args.min_new_samples}).",
            flush=True,
        )
        return {"skipped": True, **gate}

    _ensure_kaggle_ml_packages()
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token or None)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        token=hf_token or None,
    )
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tokenized = [tokenize_with_prompt_mask(sample, tokenizer, max_seq_len=args.max_seq_len) for sample in eligible]
    train_ds = Dataset.from_list(tokenized)

    def collate_fn(features: List[Dict[str, List[int]]]) -> Dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch_ids, batch_labels, batch_mask = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [pad_id] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="no",
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collate_fn,
    )
    trainer.train()

    candidate_dir = out_dir / "candidate"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_weights:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(candidate_dir))
    else:
        model.save_pretrained(str(candidate_dir))
    tokenizer.save_pretrained(str(candidate_dir))

    all_seen = sorted(seen_ids | {r["id"] for r in eligible})
    manifest = {
        "base_model": args.base_model,
        "dataset_repo": args.dataset_repo,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_eligible": len(eligible),
        "new_samples": gate["new_samples"],
        "seen_ids": all_seen,
        "merged_weights": bool(args.merge_weights),
        "manual_approval_required": True,
        "auto_release": False,
    }
    (candidate_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.no_push:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.candidate_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(candidate_dir),
            repo_id=args.candidate_repo,
            repo_type="model",
            commit_message=f"Candidate LoRA run ({len(eligible)} consented/redacted samples)",
        )
        print(f"Pushed candidate model to private repo: {args.candidate_repo}", flush=True)

    return {"skipped": False, "manifest": manifest, "candidate_dir": str(candidate_dir)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kaggle LoRA fine-tuning and HF gate for Just Notes.")
    p.add_argument("--check-only", action="store_true", help="Only check HF dataset sample threshold and exit.")
    p.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    p.add_argument("--candidate-repo", default=DEFAULT_CANDIDATE_REPO)
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--hf-token", default="")
    p.add_argument("--min-new-samples", type=int, default=int(os.environ.get("MIN_NEW_SAMPLES", DEFAULT_MIN_NEW_SAMPLES)))
    p.add_argument("--local-jsonl", type=Path, default=None, help="Optional local JSONL path instead of HF fetch.")
    p.add_argument("--held-out", nargs="*", default=[], help="Held-out JSONL files to strictly exclude.")
    p.add_argument("--output-dir", default="/kaggle/working/justnotes-lora")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--merge-weights", action="store_true")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--force", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_only:
        hf_token = _resolve_hf_token(args.hf_token)
        if not hf_token and args.local_jsonl is None:
            print(json.dumps({"should_train": False, "reason": "HF_TOKEN missing", "new_samples": 0, "total_eligible": 0}))
            return 1
        held_out_paths = [Path(p) for p in args.held_out]
        default_pairs = Path(__file__).resolve().parent.parent / "lab" / "translate_bench" / "pairs.jsonl"
        if default_pairs.exists() and default_pairs not in held_out_paths:
            held_out_paths.append(default_pairs)
        summary = run_check_only(
            dataset_repo=args.dataset_repo,
            candidate_repo=args.candidate_repo,
            hf_token=hf_token,
            min_new_samples=args.min_new_samples,
            local_jsonl=args.local_jsonl,
            held_out_paths=held_out_paths,
        )
        print(json.dumps(summary, indent=2))
        return 0

    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Rebuilding the MLX LoRA Training Recipe on Kaggle (`transformers` + `peft`)

Just Talk's `justtalk-qwen3-1.7b-v6.2` model was originally fine-tuned with Apple **MLX** (`mlx-lm`) on Apple Silicon. Kaggle runs on Linux with NVIDIA CUDA GPUs (T4 / P100 / L4) and **cannot run MLX**. This guide documents how `kaggle/train_lora.py`, `scripts/eval_candidate.py`, and `.github/workflows/train-candidate.yml` reproduce the MLX recipe faithfully in `transformers` + `peft` without training on your local Mac.

---

## 1. MLX vs. Kaggle Mapping

| Concern | Original MLX Recipe (`mlx-lm`) | Kaggle Equivalent (`kaggle/train_lora.py`) |
|---|---|---|
| Base model | `Qwen/Qwen3-1.7B` | `Qwen/Qwen3-1.7B` (`DEFAULT_BASE_MODEL`) |
| Training runtime | `mlx` + `mlx_lm.lora` (macOS unified memory) | `transformers` + `peft` + `accelerate` (CUDA GPU) |
| Chat template | Qwen3 `<\|im_start\|>` turns with thinking disabled | `build_prompt_prefix()` emitting `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` (identical to `just_notes/ai/local_model.py`) |
| Prompt loss masking | `mask_prompt: true` | `tokenize_with_prompt_mask()` sets `labels = -100` for all tokens before the assistant response |
| LoRA targets | All linear attention + MLP projections | `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])` |
| Precision | `bfloat16` on Apple Silicon | `bf16` if supported (L4/A100), else `fp16` (T4/P100) with `gradient_checkpointing=True` |
| LR schedule | Cosine decay (`~1e-4`) | `lr_scheduler_type="cosine"`, `learning_rate=1e-4`, `warmup_ratio=0.05` |
| Output artifact | LoRA adapters fused to HF weights -> GGUF `Q8_0` | Private HF candidate repo (`SahasBelbase/justtalk-qwen3-1.7b-candidate`) |

---

## 2. Rebuilding the Training Format

### 2.1 System Prompts Must Match Inference Exactly

`just_notes/ai/local_model.py` relies on a fixed system prompt prefix per task (`translate`, `cleanup`, `generate`, `edit`) so `llama.cpp` reuses its KV cache across calls. `kaggle/train_lora.py` keeps an identical `SYSTEM` mapping and builds the exact same Qwen3 no-think prefix:

```text
<|im_start|>system
{SYSTEM[task]}<|im_end|>
<|im_start|>user
{source}<|im_end|>
<|im_start|>assistant
<think>

</think>

{target}<|im_end|>
```

Everything up to and including `<think>\n\n</think>\n\n` receives `label = -100` in `tokenize_with_prompt_mask()`, so cross-entropy loss is computed **only** on `{target}<|im_end|>`.

### 2.2 Converting MLX JSONL or Contribution JSONL

Both MLX-style rows and Just Notes contribution rows are normalized by `kaggle/train_lora.py::normalize_sample`:

- **MLX prompt/completion JSONL**: `{"prompt": "...", "completion": "...", "task": "translate"}`
- **MLX chat messages JSONL**: `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`
- **Just Notes contribution JSONL**: `{"id": "...", "task": "translate", "source": "...", "target": "...", "consented": true, "redacted": true}` (also accepts `text`/`input`/`transcript` and `output`/`english`/`translation`/`cleaned`)

Every row entering training **must** satisfy `is_consented_and_redacted(row)`:

1. `consented is True`
2. `redacted is True`
3. Not `deleted`, `excluded`, or `held_out`
4. `split` is not `test`, `eval`, `held_out`, or `heldout`
5. `source` does not appear in any held-out test set (including `lab/translate_bench/pairs.jsonl`)

---

## 3. Automated Monthly Pipeline (With Human Gate)

`.github/workflows/train-candidate.yml` runs on `cron: '0 3 1 * *'` (1st of every month at 03:00 UTC) or via `workflow_dispatch`:

1. **Sample-Threshold Gate (`check-dataset`)**:
   Runs `python kaggle/train_lora.py --check-only` against the private HF dataset (`HF_DATASET_REPO`) using `HF_TOKEN`.
   - Compares eligible `consented=True` & `redacted=True` rows against `training_manifest.json` (`seen_ids`) in `HF_CANDIDATE_REPO`.
   - If `new_samples < MIN_NEW_SAMPLES` (default `200`), the workflow skips training cleanly.
2. **Kaggle GPU Training (`train-and-eval`)**:
   - Stages `/tmp/kaggle-lora-push` with `train_lora.py` and a LoRA-specific `kernel-metadata.json` (`build_lora_kernel_metadata()`).
   - Leaves `kaggle/kernel-metadata.json` untouched so `just_notes/audio/kaggle_controller.py` (`sahasbelbase/justnotes-voice-server`) continues to work.
   - Pushes the private kernel via `KAGGLE_USERNAME` / `KAGGLE_KEY` and waits for completion.
   - The Kaggle kernel pulls `HF_TOKEN` from Kaggle User Secrets, trains LoRA, and pushes the candidate weights + `training_manifest.json` to the **private** HF candidate repo.
3. **Held-Out Evaluation (`scripts/eval_candidate.py`)**:
   - Evaluates `current` vs `candidate` on the fixed held-out set (`lab/translate_bench/pairs.jsonl` + built-in list/format checks).
   - Runs `just_notes.ai.negation.flipped` negation checks, `just_notes.ai.local_model.check_output` sanity/list checks, and fact retention checks.
   - Uploads `eval_report.json` and `eval_report.md` (with `manual_approval_required: true`, `auto_release: false`) as workflow artifacts.

### Required Secrets

- **GitHub Actions Secrets**: `HF_TOKEN` (read private dataset + candidate repo), `KAGGLE_USERNAME`, `KAGGLE_KEY`
- **Kaggle User Secrets** (attached to the training notebook): `HF_TOKEN` (read private dataset + write private candidate repo)

---

## 4. Manual Human Approval & GGUF Export

The pipeline **never auto-releases** a candidate model. To promote an approved candidate after reviewing `candidate-eval-report`:

1. Download the `eval_report.md` and `eval_report.json` artifacts from the GitHub Actions run and verify:
   - `recommendation` is `"ready_for_human_review"` (`regression_detected: false`)
   - `negation_flips` did not increase (`negation_flips_delta <= 0`)
   - `list_violations` did not increase
2. On a machine with `llama.cpp` (or in a separate Colab/Kaggle export notebook), merge the LoRA adapter into `Qwen/Qwen3-1.7B` (`--merge-weights`) and convert to `Q8_0` GGUF:
   ```bash
   python llama.cpp/convert_hf_to_gguf.py ./candidate_merged --outfile justtalk-qwen3-1.7b-vNEXT-f16.gguf --outtype f16
   ./llama.cpp/build/bin/llama-quantize justtalk-qwen3-1.7b-vNEXT-f16.gguf justtalk-qwen3-1.7b-vNEXT-Q8_0.gguf Q8_0
   ```
3. Verify the quantized GGUF locally against `lab/translate_bench/run.py` and `scripts/eval_candidate.py`:
   ```bash
   PYTHONPATH=. .venv/bin/python lab/translate_bench/run.py --model justtalk-qwen3-1.7b-vNEXT-Q8_0.gguf
   ```
4. Only after passing local GGUF checks, upload the GGUF to Hugging Face and update `MODEL_FILE`, `MODEL_SHA256`, and `MODEL_SIZE` in `just_notes/ai/local_model.py`.

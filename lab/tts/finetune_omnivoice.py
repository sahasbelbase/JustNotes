"""Fine-tune OmniVoice (k2-fsa/OmniVoice, 0.6B) on Sahas's own recordings, on this Mac, watched live at
http://127.0.0.1:8767 (lab/jobs.py).

    ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python lab/tts/finetune_omnivoice.py --run lora-r16
    (run the same command again to resume from the newest checkpoint in the run folder)

Input: the folder written by prepare_omnivoice_data.py (TRAIN clips only; 8 of them are the validation
split). The 30 test clips are never read here.
Output: ~/Documents/JustNotes-lab/tts/finetune/omnivoice/runs/<run>/
  checkpoint-<step>/  last 2 kept (adapter.safetensors + adapter_config.json + trainer_state.pt)
  best/               lowest validation loss so far (adapter only), for eval_finetuned.py
  samples/            the two fixed sentences, every --sample-every steps (also on the dashboard)
  train.log, run_config.json

Method (default): LoRA r=16, alpha=32, dropout 0.05 on the LLM's q/k/v/o/gate/up/down projections, with
audio_embeddings and audio_heads trained in full: upstream's LoRA defaults (docs/lora_finetuning.md).
--method full trains every weight (upstream run_finetune.sh, lr 1e-5); it needs ~10 GB more memory.

Training objective and data handling are upstream's own code: OmniVoiceSampleProcessor (random prompt
prefix 0-30 %, random mask ratio 0-100 %, 10 % unconditional, language id on 80 % of samples) and
PaddingDataCollator (SDPA, bidirectional 4D mask), with the fine-tune config values from
examples/config/train_config_finetune_lora.json. The trainer loop is ours (single device, MPS), because
upstream's uses accelerate + tensorboard and 0.2.1 lacks LoRA.

Validation loss is deterministic: the 8 validation clips, each masked 4 fixed ways (seeded once), so
points on the curve are comparable. Train loss is noisy by nature (each step draws a new mask ratio).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # repo root, for lab.jobs
from omnivoice_ft import AUDIO_IO, FT_ROOT, LORA_TARGETS, MODEL_DIR, REFS, apply_lora, load_base  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from common import peak_memory, write_wav  # noqa: E402
from lab.jobs import Job  # noqa: E402

# Two fixed sentences for listening during training: in neither the train nor the test set.
SAMPLES = [
    ("ne", "nepali", "भोलि बिहान हामी सबै मिलेर नयाँ कार्यालय हेर्न जाँदैछौँ।"),
    ("mixed", "mixed", "आजको standup मा सबैले आफ्नो update छोटकरीमा दिनुहोस्।"),
]
# Fine-tune values from examples/config/train_config_finetune_lora.json
PROC = dict(prompt_ratio_range=(0.0, 0.3), mask_ratio_range=(0.0, 1.0), drop_cond_ratio=0.1, language_ratio=0.8,
            use_pinyin_ratio=0.0, instruct_ratio=0.0, only_instruct_ratio=0.0)
VAL_REPEATS = 4
VAL_SEED = 1234
# Changing these on resume would silently change what is being trained
FIXED_ON_RESUME = ("method", "lora_r", "lora_alpha", "lora_dropout", "no_audio_io", "steps", "lr", "warmup",
                   "weight_decay", "batch_tokens", "max_batch", "grad_accum", "precision", "seed", "data")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="lora-r16", help="run name: folder under finetune/omnivoice/runs/")
    p.add_argument("--data", default=str(FT_ROOT / "data"))
    p.add_argument("--method", choices=["lora", "full"], default="lora")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--no-audio-io", action="store_true", help="LoRA only: keep audio_embeddings/audio_heads frozen")
    p.add_argument("--steps", type=int, default=600, help="optimizer steps for the whole run (sets the LR schedule)")
    p.add_argument("--lr", type=float, default=None, help="default 1e-4 for lora, 1e-5 for full (upstream)")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (default max(10, 3%% of --steps))")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--batch-tokens", type=int, default=1024,
                   help="padded tokens (B x longest) per micro-batch; the longest clip is ~845 tokens")
    p.add_argument("--max-batch", type=int, default=16, help="clips per micro-batch at most")
    p.add_argument("--grad-accum", type=int, default=4, help="micro-batches per optimizer step")
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16",
                   help="autocast dtype for the forward pass; weights, optimizer and LoRA stay float32")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False,
                   help="gradient checkpointing in the LLM: measured 2x845 tokens 6.5 GB instead of 19 GB peak, "
                        "but about 2x slower per step on mps")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--sample-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--no-start-sample", action="store_true", help="skip the step-0 samples of the untouched model")
    p.add_argument("--stop-after", type=int, default=0, help="stop this session after this many steps (0 = run to --steps)")
    p.add_argument("--resume", default="auto", help="auto (newest checkpoint in the run folder), a checkpoint path, or none")
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.lr is None:
        a.lr = 1e-4 if a.method == "lora" else 1e-5
    if a.warmup is None:
        a.warmup = max(10, round(0.03 * a.steps))
    if a.device == "mps" and not torch.backends.mps.is_available():
        print("mps not available, using cpu")
        a.device = "cpu"
    if a.device == "cuda" and a.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("this GPU has no bf16 (e.g. T4, P100): use --precision fp16, which adds a grad scaler")
    return a


def gpu_gb(device: torch.device) -> float:
    """Memory the GPU backend holds now (mps driver, or cuda reserved)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device.type == "cuda":
        return torch.cuda.memory_reserved() / 2**30
    return 0.0


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def read_split(data: Path, split: str) -> list:
    import tarfile

    out = []
    for line in (data / "tokens" / split / "data.lst").read_text().splitlines():
        if not line.strip():
            continue
        tar_path, jsonl_path, _, _ = line.split()
        labels = {}
        for s in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
            if s.strip():
                d = json.loads(s)
                labels[d["id"]] = d
        with tarfile.open(tar_path) as tar:
            for m in tar.getmembers():
                key = m.name.rsplit(".", 1)[0]
                arr = np.load(io.BytesIO(tar.extractfile(m).read()))
                out.append({"audio_tokens": torch.from_numpy(arr), "label": labels[key]})
    for s in out:
        if s["label"]["id"].startswith("test"):
            raise SystemExit(f"refusing: test clip {s['label']['id']} found in {split}")
    return sorted(out, key=lambda s: s["label"]["id"])


def pack(processed: list, batch_tokens: int, max_batch: int) -> list:
    """Group similar lengths so padding stays small: longest first, add while B x longest <= batch_tokens."""
    batches, cur = [], []
    for s in sorted(processed, key=lambda s: -s["length"]):
        if cur and ((len(cur) + 1) * cur[0]["length"] > batch_tokens or len(cur) >= max_batch):
            batches.append(cur)
            cur = []
        cur.append(s)
    if cur:
        batches.append(cur)
    return batches


def main() -> None:
    args = parse_args()
    out = FT_ROOT / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "train.log")
    device = torch.device(args.device)
    data = Path(args.data).expanduser()

    from omnivoice.data.collator import PaddingDataCollator
    from omnivoice.data.processor import OmniVoiceSampleProcessor

    # ---- resume target and config check
    ckpt = None
    if args.resume == "auto":
        found = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        ckpt = found[-1] if found else None
    elif args.resume != "none":
        ckpt = Path(args.resume).expanduser()
    if ckpt is not None:
        saved = json.loads((ckpt / "adapter_config.json").read_text())["args"]
        diff = {k: (saved.get(k), getattr(args, k)) for k in FIXED_ON_RESUME if saved.get(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f"resume from {ckpt}: these settings differ from the saved run {diff}. "
                             "Use the same settings, a new --run name, or --resume none.")
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")

    # ---- data
    train = read_split(data, "train")
    val = read_split(data, "dev")
    if {s["label"]["id"] for s in train} & {s["label"]["id"] for s in val}:
        raise SystemExit("train and validation overlap")
    log(f"data: {len(train)} train clips ({sum(s['audio_tokens'].shape[1] for s in train)} audio tokens), "
        f"{len(val)} validation clips: {', '.join(s['label']['id'] for s in val)}")

    # ---- model
    t0 = time.perf_counter()
    model = load_base(args.device)  # fp32 weights; audio tokenizer stays on CPU (no MPS support)
    for prm in model.parameters():
        prm.requires_grad_(False)
    n_lora = 0
    if args.method == "lora":
        n_lora = apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)  # adapters made on the weights' device
        for n, prm in model.named_parameters():
            if "lora_" in n or (not args.no_audio_io and n.split(".")[0] in AUDIO_IO):
                prm.requires_grad_(True)
    else:
        for n, prm in model.named_parameters():
            if not n.startswith("audio_tokenizer"):
                prm.requires_grad_(True)
    if device.type == "mps":  # the Higgs tokenizer does not run on mps; on cuda it stays on the GPU
        model.audio_tokenizer.to("cpu")
    if args.grad_ckpt:
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(n, prm) for n, prm in model.named_parameters() if prm.requires_grad]
    n_train = sum(prm.numel() for _, prm in trainable)
    n_all = sum(prm.numel() for n, prm in model.named_parameters() if not n.startswith("audio_tokenizer"))
    log(f"model loaded in {time.perf_counter() - t0:.1f} s; method {args.method}, LoRA layers {n_lora}, "
        f"trainable {n_train:,} of {n_all:,} ({100 * n_train / n_all:.2f} %)")

    tok = model.text_tokenizer
    proc = OmniVoiceSampleProcessor(text_tokenizer=tok, num_channels=8, audio_mask_id=1024, **PROC)
    collate = PaddingDataCollator(proc, args.batch_tokens)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.precision)
    # fp16 needs loss scaling against underflow; only cuda has a scaler here (bf16 and fp32 need none)
    scaler = torch.amp.GradScaler("cuda", enabled=amp is torch.float16 and device.type == "cuda")
    if amp is torch.float16 and not scaler.is_enabled():
        log("note: fp16 autocast without a grad scaler; use bf16 unless you have a reason")

    def forward(batch: dict):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            return model(**batch).loss

    # ---- fixed validation batches (one clip per batch so each clip counts equally)
    with torch.random.fork_rng(devices=[]):
        state = random.getstate()
        random.seed(VAL_SEED)
        torch.default_generator.manual_seed(VAL_SEED)
        val_items = [(s["label"]["lang"], collate([proc(s)])) for _ in range(VAL_REPEATS) for s in val]
        random.setstate(state)

    def validate() -> dict:
        model.eval()
        per = {}
        with torch.no_grad():
            for lang, b in val_items:
                per.setdefault(lang, []).append(forward(b).item())
        model.train()
        model.audio_tokenizer.eval()
        res = {k: float(np.mean(v)) for k, v in per.items()}
        res["all"] = float(np.mean([x for v in per.values() for x in v]))
        return res

    def epoch_batches(epoch: int) -> list:
        """Same epoch -> same shuffle, masks and batches, so a resume continues exactly where it stopped."""
        with torch.random.fork_rng(devices=[]):
            state = random.getstate()
            seed = args.seed * 100003 + epoch
            random.seed(seed)
            torch.default_generator.manual_seed(seed)
            order = list(range(len(train)))
            random.shuffle(order)
            batches = pack([proc(train[i]) for i in order], args.batch_tokens, args.max_batch)
            random.shuffle(batches)
            random.setstate(state)
        return [collate(b) for b in batches]

    # ---- reference prompts for the listening samples (same refs as the bake-off)
    refs = json.loads(REFS.read_text(encoding="utf-8"))
    prompts = {lang: model.create_voice_clone_prompt(ref_audio=refs[lang]["wav"], ref_text=refs[lang]["text"])
               for lang, _, _ in SAMPLES}
    (out / "samples").mkdir(exist_ok=True)

    def make_samples(step: int) -> None:
        model.eval()
        for lang, label, text in SAMPLES:
            t = time.perf_counter()
            torch.manual_seed(0)
            audio = model.generate(text=text, language="npi", voice_clone_prompt=prompts[lang])[0]
            path = out / "samples" / f"step{step:05d}_{label}.wav"
            secs = write_wav(path, audio, model.sampling_rate)
            job.sample(step, label, path, text)
            log(f"sample step {step} {label}: {secs:.1f} s audio in {time.perf_counter() - t:.1f} s -> {path}")
        model.train()
        model.audio_tokenizer.eval()
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- optimizer and schedule (as upstream: AdamW, cosine with warmup)
    from transformers import get_cosine_schedule_with_warmup

    opt = torch.optim.AdamW([prm for _, prm in trainable], lr=args.lr, weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=args.warmup, num_training_steps=args.steps)

    st = {"step": 0, "epoch": 0, "batch_pos": 0, "best_val": None, "best_step": None, "step_times": []}
    job = Job(f"omnivoice-ft-{args.run}", f"OmniVoice fine-tune: {args.run}", total=args.steps, unit="steps")

    def save(dirname: str, with_state: bool) -> Path:
        final = out / dirname
        tmp = out / f".tmp-{dirname}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        save_file({n: prm.detach().float().cpu().contiguous() for n, prm in trainable}, str(tmp / "adapter.safetensors"))
        cfg = {"method": args.method, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_layers": n_lora,
               "lora_targets": list(LORA_TARGETS), "audio_io_trained": args.method == "full" or not args.no_audio_io,
               "base_model": str(MODEL_DIR), "step": st["step"], "val_loss": st.get("last_val"), "args": vars(args)}
        (tmp / "adapter_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        if with_state:
            rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
            if device.type == "mps":
                rng["mps"] = torch.mps.get_rng_state()
            elif device.type == "cuda":
                rng["cuda"] = torch.cuda.get_rng_state()
            torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                        "state": st, "rng": rng}, tmp / "trainer_state.pt")
            (tmp / "job_state.json").write_text(json.dumps({k: job.data.get(k) for k in ("series", "samples", "stats")},
                                                           ensure_ascii=False), encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        if with_state:  # keep the last 2 regular checkpoints
            for old in sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))[:-2]:
                shutil.rmtree(old)
        return final

    # ---- resume
    if ckpt is not None:
        weights = load_file(str(ckpt / "adapter.safetensors"))
        params = dict(trainable)
        if set(weights) != set(params):
            raise SystemExit(f"checkpoint tensors do not match the trainable set ({len(weights)} vs {len(params)})")
        with torch.no_grad():
            for n, v in weights.items():
                params[n].copy_(v.to(device))
        ts = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(ts["optimizer"])
        sched.load_state_dict(ts["scheduler"])
        st.update(ts["state"])
        random.setstate(ts["rng"]["python"])
        torch.set_rng_state(ts["rng"]["torch"])
        if device.type == "mps" and "mps" in ts["rng"]:
            torch.mps.set_rng_state(ts["rng"]["mps"])
        elif device.type == "cuda" and "cuda" in ts["rng"]:
            torch.cuda.set_rng_state(ts["rng"]["cuda"])
        if ts.get("scaler"):
            scaler.load_state_dict(ts["scaler"])
        js = json.loads((ckpt / "job_state.json").read_text(encoding="utf-8"))
        for k, v in js.items():
            if v is not None:
                job.data[k] = v
        log(f"resumed from {ckpt} at step {st['step']} (epoch {st['epoch']}, batch {st['batch_pos']})")

    def stats(extra: dict | None = None) -> dict:
        mem = {}
        if device.type == "mps":
            mem = {"mps_driver_gb": round(gpu_gb(device), 2)}
        elif device.type == "cuda":
            mem = {"cuda_reserved_gb": round(gpu_gb(device), 2),
                   "peak_cuda_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        st["peak_driver_gb"] = max(st.get("peak_driver_gb", 0), mem.get("mps_driver_gb", mem.get("cuda_reserved_gb", 0)))
        times = st["step_times"][-50:]
        return {"step": st["step"], "epoch": st["epoch"], "lr": f"{sched.get_last_lr()[0]:.2e}",
                "s_per_step": round(float(np.median(times)), 2) if times else None,
                "best_val": None if st["best_val"] is None else round(st["best_val"], 4), "best_step": st["best_step"],
                **mem, "peak_mps_driver_gb": st["peak_driver_gb"],
                "peak_phys_footprint_gb": round(peak_memory().get("peak_phys_footprint_mb", 0) / 1024, 2), **(extra or {})}

    def run_validation() -> None:
        t = time.perf_counter()
        v = validate()
        st["last_val"] = v["all"]
        job.point("loss/validation", st["step"], round(v["all"], 4))
        log(f"validation step {st['step']}: {v['all']:.4f} "
            f"({', '.join(f'{k} {x:.4f}' for k, x in v.items() if k != 'all')}) in {time.perf_counter() - t:.1f} s")
        if st["step"] > 0 and (st["best_val"] is None or v["all"] < st["best_val"]):
            st["best_val"], st["best_step"] = v["all"], st["step"]
            save("best", with_state=False)
            log(f"new best validation loss {v['all']:.4f} at step {st['step']} -> {out / 'best'}")
        elif st["step"] == 0:
            st["base_val"] = v["all"]
        job.update(force=True, stats=stats({"val_" + k: round(x, 4) for k, x in v.items()}))

    def on_term(signum, frame):  # a plain kill (SIGTERM) saves a checkpoint like Ctrl-C does
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    model.train()
    model.audio_tokenizer.eval()
    log(f"run {args.run}: {args.steps} steps, lr {args.lr}, warmup {args.warmup}, micro-batch <= {args.batch_tokens} "
        f"padded tokens x {args.grad_accum} accum, {args.precision}, grad ckpt {args.grad_ckpt}, device {device}")
    try:
        if st["step"] == 0:
            run_validation()
            if not args.no_start_sample:
                make_samples(0)
        session_start = st["step"]
        window = []
        batches = epoch_batches(st["epoch"])
        steps_per_epoch = math.ceil(len(batches) / args.grad_accum)
        log(f"{len(batches)} micro-batches per epoch = {steps_per_epoch} optimizer steps per epoch")
        while st["step"] < args.steps:
            if st["batch_pos"] >= len(batches):
                st["epoch"] += 1
                st["batch_pos"] = 0
                batches = epoch_batches(st["epoch"])
            group = batches[st["batch_pos"]: st["batch_pos"] + args.grad_accum]
            t = time.perf_counter()
            for b in group:
                loss = forward(b)
                scaler.scale(loss / len(group)).backward()
                window.append(loss.item())
            scaler.unscale_(opt)  # no-op when the scaler is off
            gnorm = torch.nn.utils.clip_grad_norm_([prm for _, prm in trainable], args.max_grad_norm).item()
            scaler.step(opt)  # skips the step if fp16 gradients overflowed
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            st["step_times"].append(round(time.perf_counter() - t, 3))
            st["step"] += 1
            st["batch_pos"] += len(group)
            if not math.isfinite(window[-1]):
                raise RuntimeError(f"loss is {window[-1]} at step {st['step']}")

            if st["step"] % args.log_every == 0:
                tl = float(np.mean(window))
                window = []
                job.point("loss/train", st["step"], round(tl, 4))
                job.update(done=st["step"], note=f"step {st['step']}/{args.steps}, epoch {st['epoch']}, train loss {tl:.3f}",
                           stats=stats({"train_loss": round(tl, 4), "grad_norm": round(gnorm, 3)}))
                log(f"step {st['step']} epoch {st['epoch']} train {tl:.4f} grad {gnorm:.3f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {st['step_times'][-1]:.2f} s/step "
                    f"{device.type} {gpu_gb(device):.1f} GB")
            if st["step"] % args.eval_every == 0 or st["step"] == args.steps:
                run_validation()
            if st["step"] % args.sample_every == 0 or st["step"] == args.steps:
                make_samples(st["step"])
            stop = args.stop_after and st["step"] - session_start >= args.stop_after
            if st["step"] % args.save_every == 0 or st["step"] == args.steps or stop:
                if st["step"] % args.eval_every and st["step"] != args.steps:
                    run_validation()  # every checkpoint carries a validation number
                path = save(f"checkpoint-{st['step']}", with_state=True)
                log(f"saved {path}")
            if stop:
                log(f"stopping after {args.stop_after} steps this session (resume with the same command)")
                job.finish("done", note=f"paused at step {st['step']}/{args.steps}; run the same command to resume")
                return
        job.update(done=st["step"])
        job.finish("done", note=f"finished {st['step']} steps; best validation {st['best_val']:.4f} at step {st['best_step']}")
        log(f"done. best validation {st['best_val']:.4f} at step {st['best_step']} -> {out / 'best'}")
    except KeyboardInterrupt:
        path = save(f"checkpoint-{st['step']}", with_state=True)
        log(f"interrupted at step {st['step']}, saved {path}; run the same command to resume")
        job.finish("done", note=f"stopped at step {st['step']}; run the same command to resume")
    except BaseException as e:
        log(f"FAILED at step {st['step']}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        job.finish("failed", note=f"{type(e).__name__}: {str(e)[:200]}")
        raise


if __name__ == "__main__":
    main()

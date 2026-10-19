"""Shared bits for fine-tuning OmniVoice on Sahas's voice: paths, language map, and a small LoRA.

Used by prepare_omnivoice_data.py, finetune_omnivoice.py and eval_finetuned.py (run all three with the
omnivoice env: ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python).

Why our own LoRA: the installed omnivoice 0.2.1 has no LoRA support (it landed later upstream and needs
peft, which is not installed). This one mirrors upstream's defaults (docs/lora_finetuning.md): low-rank
adapters on the LLM's q/k/v/o/gate/up/down projections, audio_embeddings and audio_heads trained in full.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

# Everything stays on this Mac: no hub calls, no telemetry. Set before torch/transformers are imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(Path.home() / "Documents" / "JustNotes-lab" / "tts" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

LAB = Path(os.environ.get("JUSTNOTES_LAB") or Path.home() / "Documents" / "JustNotes-lab")
MODEL_DIR = LAB / "tts" / "models" / "omnivoice"
DATASET = LAB / "voice" / "step1" / "dataset"
FT_ROOT = LAB / "tts" / "finetune" / "omnivoice"
REFS = LAB / "tts" / "bakeoff" / "refs" / "refs.json"
# Same map as run_omnivoice.py: mixed lines are Nepali-matrix, so "npi"
LANG = {"ne": "npi", "en": "en", "mixed": "npi"}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
AUDIO_IO = ("audio_embeddings", "audio_heads")


class LoRALinear(nn.Module):
    """y = base(x) + (dropout(x) A^T B^T) * alpha/r. B starts at zero, so step 0 equals the base model."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same init as peft
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        delta = F.linear(F.linear(self.dropout(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return self.base(x) + delta * self.scaling

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        w = self.base.weight
        w.add_((self.lora_B.float() @ self.lora_A.float()).to(w.dtype) * self.scaling)
        return self.base


def apply_lora(model, r: int, alpha: float, dropout: float, targets=LORA_TARGETS) -> int:
    """Wrap every nn.Linear in model.llm whose name ends with a target. Returns how many were wrapped."""
    found = []
    for name, module in model.llm.named_modules():
        for child_name, child in module.named_children():
            if child_name in targets and isinstance(child, nn.Linear):
                found.append((module, child_name, child))
    for parent, child_name, child in found:
        setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
    return len(found)


def merge_lora(model) -> int:
    """Fold every LoRALinear back into a plain nn.Linear (for inference)."""
    found = []
    for module in model.llm.modules():
        for child_name, child in module.named_children():
            if isinstance(child, LoRALinear):
                found.append((module, child_name, child))
    for parent, child_name, child in found:
        setattr(parent, child_name, child.merged())
    return len(found)


def load_base(device: str, dtype=torch.float32):
    """The pretrained model with its text tokenizer, audio tokenizer (kept on CPU on mps) and duration
    estimator, i.e. ready for generate()."""
    from omnivoice import OmniVoice

    return OmniVoice.from_pretrained(str(MODEL_DIR), device_map=device, dtype=dtype, attn_implementation="sdpa")


def load_finetuned(checkpoint: Path, device: str, dtype=torch.float32):
    """Base model + a checkpoint from finetune_omnivoice.py, merged, ready for generate()."""
    from safetensors.torch import load_file

    checkpoint = Path(checkpoint)
    cfg = json.loads((checkpoint / "adapter_config.json").read_text())
    model = load_base(device, torch.float32)
    if cfg["method"] == "lora":
        n = apply_lora(model, cfg["lora_r"], cfg["lora_alpha"], 0.0, tuple(cfg["lora_targets"]))
        if n != cfg["lora_layers"]:
            raise SystemExit(f"checkpoint has {cfg['lora_layers']} LoRA layers, this model gave {n}")
    weights = load_file(str(checkpoint / "adapter.safetensors"))
    params = dict(model.named_parameters())
    missing = [k for k in weights if k not in params]
    if missing:
        raise SystemExit(f"{len(missing)} checkpoint tensors have no place in the model, e.g. {missing[:3]}")
    with torch.no_grad():
        for k, v in weights.items():
            params[k].copy_(v.to(params[k].device, params[k].dtype))
    if cfg["method"] == "lora":
        merge_lora(model)
    if dtype != torch.float32:  # like run_omnivoice.py on mps (float16); audio tokenizer stays float32
        for part in (model.llm, model.audio_embeddings, model.audio_heads):
            part.to(dtype)
    model.eval()
    return model, cfg

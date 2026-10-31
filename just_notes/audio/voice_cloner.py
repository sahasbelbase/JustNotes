"""On-device Zero-Shot Voice Cloning engine (OmniVoice).

Uses the 3 enrolled reference takes (English, Nepali, mixed) to generate speech
in the user's exact voice on Apple Silicon GPU (Metal / MPS) without cloud dependencies.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..paths import app_data_dir, model_home
from .voice_profile import VoiceProfile, read_take_wav

MODEL_NAME = "omnivoice"
HF_REPO = "k2-fsa/OmniVoice"
APPROX_SIZE_GB = 3.3


def get_omnivoice_dir() -> Path:
    """Folder where the OmniVoice weights are stored on this Mac."""
    # Check existing paths
    for base in [model_home(MODEL_NAME), app_data_dir() / "models"]:
        p = base / MODEL_NAME
        if p.exists() and (p / "model.safetensors").exists():
            return p
    # Default location for new download
    return app_data_dir() / "models" / MODEL_NAME


def is_omnivoice_downloaded() -> bool:
    """True if model weights are present on disk."""
    p = get_omnivoice_dir()
    return (
        p.exists()
        and (p / "model.safetensors").exists()
        and (p / "config.json").exists()
    )


def is_omnivoice_runtime_available() -> bool:
    """True if PyTorch and OmniVoice are importable."""
    try:
        import torch  # noqa: F401
        import omnivoice  # noqa: F401
        return True
    except ImportError:
        return False


def is_cloner_available() -> bool:
    """True if both model weights and runtime dependencies are ready."""
    return is_omnivoice_downloaded() and is_omnivoice_runtime_available()


class VoiceCloner:
    """Singleton runner for zero-shot voice cloning."""

    _instance: Optional["VoiceCloner"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._model = None
        self._loaded_device = None

    @classmethod
    def get(cls) -> "VoiceCloner":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def is_ready(self) -> bool:
        return is_cloner_available()

    def generate(
        self,
        text: str,
        lang: str = "en",
        profile: Optional[VoiceProfile] = None,
        seed: int = 0,
    ) -> Optional[np.ndarray]:
        """
        Generate audio (24 kHz float32 in [-1.0, 1.0]) for `text` using the enrolled profile.
        """
        if not self.is_ready():
            return None

        profile = profile or VoiceProfile.load()
        if not profile:
            return None

        # Pick best reference take based on target language
        ref_pid = "mixed"
        if lang == "ne":
            ref_pid = "ne" if "ne" in profile.clips else "mixed"
        elif lang == "en":
            ref_pid = "en" if "en" in profile.clips else "mixed"

        ref_path = profile.clip_path(ref_pid)
        if not ref_path or not ref_path.exists():
            return None

        ref_texts = {
            "en": "The quick brown fox jumps over the lazy dog, and I am testing my microphone.",
            "ne": "म सहस हुँ, यो मेरो आवाज हो र म Just Notes चलाउँदै छु।",
            "mixed": "Tomorrow's meeting is at ten, so please मलाई report पठाइदिनुहोस्।",
        }
        ref_text = ref_texts.get(ref_pid, ref_texts["en"])

        try:
            import torch
            from omnivoice import OmniVoice

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            model_dir = str(get_omnivoice_dir())

            if self._model is None or self._loaded_device != device:
                self._model = OmniVoice.from_pretrained(
                    model_dir,
                    device_map=device,
                    dtype=torch.float16 if device == "mps" else torch.float32,
                )
                self._loaded_device = device

            prompt = self._model.create_voice_clone_prompt(
                ref_audio=str(ref_path),
                ref_text=ref_text,
            )

            lang_map = {"ne": "npi", "en": "en", "mixed": "npi"}
            omni_lang = lang_map.get(lang, "en")

            torch.manual_seed(seed)
            audio = self._model.generate(
                text=text,
                language=omni_lang,
                voice_clone_prompt=prompt,
            )[0]

            if device == "mps":
                torch.mps.synchronize()

            if hasattr(audio, "cpu"):
                audio = audio.cpu().numpy()

            return audio.astype(np.float32)

        except Exception as e:
            print(f"[VoiceCloner] Generation error: {e}", file=sys.stderr)
            return None


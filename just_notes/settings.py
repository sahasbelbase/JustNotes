"""Settings, saved as JSON in the app's data folder. Every field has a default, so an old or missing
file never stops the app."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

from .paths import app_data_dir

# Picked from the notes benchmark: Gemma 4 E4B (97% supported, 0 contradictions), Qwen3.5-9B (93%, 2 contradictions).
NOTES_MODEL_PREFERENCE = (
    "gemma-4-E4B-it-Q8_0.gguf",
    "Qwen3.5-9B-Q4_K_M.gguf",
    "Qwen3.5-4B-Q8_0.gguf",
)


@dataclass
class Settings:
    language: str = "mixed"  # mixed | ne | en
    listen_to: str = "room"  # room | room_and_call (call audio needs the macOS helper, not built yet)
    notes_model: str = ""  # a file in local-ai/; "" = the first of NOTES_MODEL_PREFERENCE on this Mac
    keep_audio: str = "always"  # always | 30_days | never
    appearance: str = "system"  # system | light | dark
    open_at_login: bool = False
    names_and_words: str = ""  # spelled right in transcripts and notes
    cloud_ai: bool = False  # off: nothing leaves this Mac
    voice_engine: str = "system"  # system | remote_cloned
    voice_cloner_url: str = ""  # Kaggle or remote OmniVoice URL

    @classmethod
    def path(cls) -> Path:
        return app_data_dir() / "settings.json"

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Settings":
        path = path or cls.path()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Optional[Path] = None) -> None:
        path = Path(path or self.path())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        tmp.replace(path)

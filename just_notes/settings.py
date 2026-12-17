"""Settings, saved as JSON in the app's data folder. Every field has a default, so an old or missing
file never stops the app."""

from __future__ import annotations

import json
import os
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

DEFAULT_CLOUD_API_BASE = "https://api.openai.com/v1"
DEFAULT_CLOUD_MODEL = "gpt-4o-mini"


def cloud_api_key_path() -> Path:
    return app_data_dir() / "cloud_api_key"


def load_cloud_api_key(path: Optional[Path] = None) -> str:
    target = Path(path or cloud_api_key_path())
    try:
        return target.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_cloud_api_key(key: str, path: Optional[Path] = None) -> None:
    """Persist the cloud API key in a dedicated file with owner-only (0600) permissions."""
    target = Path(path or cloud_api_key_path())
    cleaned = (key or "").strip()
    if not cleaned:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (cleaned + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


@dataclass
class Settings:
    language: str = "mixed"  # mixed | ne | en
    listen_to: str = "room"  # room | room_and_call
    notes_model: str = ""  # a file in local-ai/; "" = the first of NOTES_MODEL_PREFERENCE on this Mac
    keep_audio: str = "always"  # always | 30_days | never
    appearance: str = "system"  # system | light | dark
    open_at_login: bool = False
    names_and_words: str = ""  # custom glossary: spelled right in transcripts and notes
    cloud_ai: bool = False  # off by default: nothing leaves this device
    cloud_api_base: str = DEFAULT_CLOUD_API_BASE
    cloud_model: str = DEFAULT_CLOUD_MODEL
    mcp_enabled: bool = False  # off by default: local-only 127.0.0.1 MCP server
    mcp_port: int = 8765
    voice_engine: str = "system"  # system | remote_cloned
    voice_cloner_url: str = ""  # Kaggle or remote OmniVoice URL
    contribute_enabled: bool = False  # off by default: nothing leaves this device automatically
    contribute_consent_confirmed: bool = False
    contribute_repo_id: str = ""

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

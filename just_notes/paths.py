"""Where Just Notes keeps its data, and where it finds speech and AI models.

Models are looked up in Just Notes' own folder first, then in Just Talk's, read only, so a Mac
with Just Talk installed doesn't download Kriti, the on-device model or CAM++ a second time.
Nothing is ever written to Just Talk's folder.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

APP_NAME = "JustNotes"


def _support_dir(name: str) -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / name
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / name
    xdg_data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg_data) / name


def app_data_dir() -> Path:
    return _support_dir(APP_NAME)


def models_dir() -> Path:
    """Just Notes' own models folder: where anything it downloads goes."""
    return app_data_dir() / "models"


def just_talk_models_dir() -> Path:
    return _support_dir("JustTalk") / "models"


def model_search_dirs() -> List[Path]:
    return [models_dir(), just_talk_models_dir()]


def model_home(relative: str) -> Path:
    """The models folder that has `relative` in it (e.g. "kriti-onnx-v1"), else Just Notes' own
    folder, which is where it would be downloaded to."""
    for base in model_search_dirs():
        if (base / relative).exists():
            return base
    return models_dir()

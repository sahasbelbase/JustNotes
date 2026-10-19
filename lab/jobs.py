"""Progress files for long lab jobs (downloads, tests, training), shown at http://127.0.0.1:8767.

Each job writes ~/Documents/JustNotes-lab/jobs/<name>.json (or $JUSTNOTES_LAB/jobs/...):
{"title", "state": running|done|failed, "done", "total", "unit", "note", "started", "updated", "items": [...]}
and, for training, "series" (curves such as loss), "stats" (latest numbers) and "samples" (audio to listen to).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def lab_dir() -> Path:
    return Path(os.environ.get("JUSTNOTES_LAB") or Path.home() / "Documents" / "JustNotes-lab")


def jobs_dir() -> Path:
    d = lab_dir() / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


class Job:
    def __init__(self, name: str, title: str, total: float = 0, unit: str = ""):
        self.path = jobs_dir() / f"{name}.json"
        self.data = {"title": title, "state": "running", "done": 0, "total": total, "unit": unit, "note": "",
                     "started": int(time.time()), "updated": int(time.time()), "items": []}
        self._last = 0.0
        self.save()

    def update(self, force: bool = False, **fields) -> None:
        self.data.update(fields)
        if force or time.time() - self._last > 1:
            self.save()

    def point(self, series: str, x: float, y: float) -> None:
        """One value on a curve, e.g. point("loss/train", step, 2.31). Curves that share the part
        before "/" are drawn on one chart ("loss/train" and "loss/held-out")."""
        self.data.setdefault("series", {}).setdefault(series, []).append([x, y])
        self.update()

    def sample(self, step: int, label: str, file, text: str = "") -> None:
        """Audio made during training, playable on the dashboard. The file must be inside the lab folder."""
        self.data.setdefault("samples", []).append({"step": step, "label": label, "file": str(file), "text": text})
        self.update(force=True)

    def finish(self, state: str = "done", note: str = "") -> None:
        self.update(force=True, state=state, note=note or self.data["note"])

    def save(self) -> None:
        self._last = time.time()
        self.data["updated"] = int(self._last)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)


def all_jobs() -> list:
    out = []
    for p in sorted(jobs_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            out.append({"name": p.stem, **json.loads(p.read_text(encoding="utf-8"))})
        except (OSError, ValueError):
            continue
    return out

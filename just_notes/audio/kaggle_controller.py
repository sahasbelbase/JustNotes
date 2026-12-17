"""Kaggle GPU Voice Server Orchestrator for Just Notes.

Manages pushing, launching, and auto-discovering the remote OmniVoice GPU server
on Kaggle with zero manual URL copying.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

from ..settings import Settings
from .voice_cloner import normalize_server_url, test_remote_server

DEFAULT_KERNEL_ID = "sahasbelbase/justnotes-voice-server"
DEFAULT_CHANNEL = "justnotes_voice_sahas"


def find_kaggle_cli() -> Optional[str]:
    """Locate the kaggle binary."""
    cand = shutil.which("kaggle")
    if cand and os.path.exists(cand):
        return cand
    for p in [
        Path.home() / ".local" / "bin" / "kaggle",
        Path("/usr/local/bin/kaggle"),
        Path("/opt/homebrew/bin/kaggle"),
    ]:
        if p.exists():
            return str(p)
    return None


def get_kaggle_token() -> Optional[str]:
    """Retrieve Kaggle API token from settings, env, or repo .env."""
    # 1. Environment
    tok = os.environ.get("KAGGLE_API_TOKEN")
    if tok:
        return tok.strip()

    # 2. Repo .env
    repo_env = Path(__file__).resolve().parent.parent.parent / ".env"
    if repo_env.exists():
        for line in repo_env.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ").strip()
            if line.startswith("KAGGLE_API_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"')
            if line.startswith("KGAT_"):
                return line

    return None


def get_kaggle_env() -> dict[str, str]:
    """Prepare environment dict with KAGGLE_API_TOKEN."""
    env = dict(os.environ)
    token = get_kaggle_token()
    if token:
        env["KAGGLE_API_TOKEN"] = token
    return env


def check_server_status() -> Tuple[str, str]:
    """
    Check if the Kaggle kernel is currently running.
    Returns (state, description):
      - 'running': Kernel is active
      - 'queued': Container is provisioning
      - 'stopped': Not currently running
      - 'unavailable': Kaggle CLI or token missing
    """
    cli = find_kaggle_cli()
    token = get_kaggle_token()
    if not cli or not token:
        return "unavailable", "Kaggle CLI or API token not found"

    env = get_kaggle_env()
    try:
        res = subprocess.run(
            [cli, "kernels", "status", DEFAULT_KERNEL_ID],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = (res.stdout or "") + (res.stderr or "")
        if "RUNNING" in out:
            return "running", "Kaggle GPU kernel running"
        if "QUEUED" in out:
            return "queued", "Kaggle GPU kernel queued"
        if "COMPLETE" in out:
            return "stopped", "Kaggle GPU kernel stopped"
        return "stopped", out.strip() or "Stopped"
    except Exception as e:
        return "error", str(e)


def push_and_start_server() -> Tuple[bool, str]:
    """Push server.py to Kaggle to trigger immediate start."""
    cli = find_kaggle_cli()
    token = get_kaggle_token()
    if not cli:
        return False, "Kaggle CLI tool not installed on Mac"
    if not token:
        return False, "Kaggle API token not found in .env"

    repo_dir = Path(__file__).resolve().parent.parent.parent
    kaggle_dir = repo_dir / "kaggle"
    if not kaggle_dir.exists() or not (kaggle_dir / "server.py").exists():
        return False, "kaggle/server.py script not found in repo"

    meta_file = kaggle_dir / "kernel-metadata.json"
    if not meta_file.exists():
        meta = {
            "id": DEFAULT_KERNEL_ID,
            "title": "justnotes-voice-server",
            "code_file": "server.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        meta_file.write_text(json.dumps(meta, indent=1))

    env = get_kaggle_env()
    try:
        res = subprocess.run(
            [cli, "kernels", "push", "-p", str(kaggle_dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode == 0:
            return True, "Kernel pushed successfully. Kaggle is booting GPU container."
        return False, res.stderr or res.stdout or f"Push failed (code {res.returncode})"
    except Exception as e:
        return False, str(e)


def poll_channel_for_url(
    channel: str = DEFAULT_CHANNEL,
    timeout_s: float = 120.0,
    interval_s: float = 3.0,
    status_cb: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    """
    Poll the sync channel until the Kaggle server publishes its live HTTPS URL.
    Verifies /health before returning.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", channel or ""):
        raise ValueError("Invalid Kaggle discovery channel")
    poll_url = f"https://ntfy.sh/{channel}/raw?poll=1&since=10m"
    deadline = time.time() + timeout_s

    while time.time() < deadline:
        try:
            req = urllib.request.Request(poll_url, headers={"User-Agent": "JustNotes/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                try:
                    raw = resp.read(65536)
                except TypeError:
                    raw = resp.read()
                text = raw[:65536].decode("utf-8", errors="replace").strip()
                matches = re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", text)
                if matches:
                    candidate = normalize_server_url(matches[-1])
                    if status_cb:
                        status_cb(f"Testing endpoint {candidate}…")
                    ok, _ = test_remote_server(candidate, timeout=4.0)
                    if ok:
                        # Persist to settings
                        settings = Settings.load()
                        settings.voice_cloner_url = candidate
                        settings.save()
                        return candidate
        except Exception:
            pass

        if status_cb:
            remaining = int(deadline - time.time())
            status_cb(f"Waiting for Kaggle GPU to boot ({remaining}s)…")
        time.sleep(interval_s)

    return None


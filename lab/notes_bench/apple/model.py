"""Apple's on-device model (macOS 26+, nothing to download) behind the same calls as NotesModel, for the notes test.

It runs in a small Swift helper (main.swift, built on first use) because the model is only reachable from Swift.
Its context is 8192 tokens for prompt and answer together, so most meetings only fit read in parts ("chunked").
An answer that can't be read is asked for again held to the notes shape (guided generation), like the grammar
fallback in NotesModel.notes.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from just_notes.notes.summarize import CallStats, NotesError, read_answer

HERE = Path(__file__).parent
HELPER = HERE / "apple_fm"


def build() -> Path:
    source = HERE / "main.swift"
    if not HELPER.exists() or HELPER.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["swiftc", "-O", "-o", str(HELPER), str(source)], check=True)
    return HELPER


class AppleModel:
    def __init__(self):
        started = time.time()
        self.path = Path("apple-foundation-model")
        self.proc = subprocess.Popen([str(build())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        hello = json.loads(self.proc.stdout.readline())
        if "error" in hello:
            raise RuntimeError(hello["error"])
        self.n_ctx = hello["context_size"]
        self.load_sec = time.time() - started

    def _ask(self, system: str, user: str, max_tokens: int, shaped: bool = False) -> dict:
        self.proc.stdin.write(json.dumps({"system": system, "user": user, "max_tokens": max_tokens, "shaped": shaped}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def notes(self, system: str, user: str, max_tokens: int = 1500) -> tuple:
        """(notes dict as the model wrote it, CallStats, raw text), like NotesModel.notes."""
        stats, raw = CallStats(), ""
        for shaped in (False, True):
            answer = self._ask(system, user, max_tokens, shaped)
            stats.add(CallStats(prompt_tokens=answer.get("prompt_tokens", 0), output_tokens=answer.get("output_tokens", 0),
                                total_sec=answer.get("sec", 0.0), output_sec=answer.get("sec", 0.0), calls=1))
            if "error" in answer and "exceededContextWindowSize" in answer["error"]:
                raise ValueError(f"prompt doesn't fit in {self.n_ctx}: {answer['error'][:200]}")
            text = answer.get("text") or f"(error: {answer.get('error', '')[:300]})"
            raw = text if not shaped else raw + "\n----- again, held to the shape -----\n" + text
            data = read_answer(answer.get("text", ""))
            if data is not None:
                return data, stats, raw
        raise NotesError("not readable", stats, raw)

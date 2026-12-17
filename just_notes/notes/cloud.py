"""OpenAI-compatible cloud LLM client for generating meeting notes from a full transcript."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .summarize import CallStats, NotesError, read_answer

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_api_base(api_base: str) -> str:
    """Validate OpenAI-compatible base URL: require HTTPS for non-loopback hosts."""
    cleaned = (api_base or "https://api.openai.com/v1").strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not parsed.netloc or not host:
        raise ValueError("Cloud API base URL is invalid")
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in _LOOPBACK_HOSTS:
        return cleaned
    raise ValueError("Cloud API base URL must use HTTPS (http:// is allowed only for localhost/127.0.0.1)")


class OpenAINotesModel:
    """Sends the full transcript in one call to any OpenAI-compatible chat completions endpoint."""

    prefers_unified_notes = True

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        api_base: str = "https://api.openai.com/v1",
        timeout: float = 90.0,
    ):
        self.api_key = (api_key or "").strip()
        self.model = (model or "").strip() or "gpt-4o-mini"
        self.api_base = validate_api_base(api_base)
        self.timeout = timeout
        self.path = Path(self.model)

    def _post(self, payload: dict) -> dict:
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def notes(self, system: str, user: str, max_tokens: int = 2500) -> tuple:
        if not self.api_key:
            raise NotesError("Cloud API key is missing")
        started = time.time()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = self._post(payload)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if e.code == 400 and "response_format" in body:
                payload.pop("response_format", None)
                try:
                    resp = self._post(payload)
                except Exception as retry_err:
                    raise NotesError(f"Cloud API error: {retry_err}") from retry_err
            else:
                raise NotesError(f"Cloud API HTTP {e.code}: {body[:200] or e.reason}") from e
        except Exception as e:
            raise NotesError(f"Cloud API request failed: {e}") from e

        elapsed = time.time() - started
        choices = resp.get("choices") or []
        raw = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        usage = resp.get("usage") or {}
        stats = CallStats(
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            total_sec=elapsed,
            calls=1,
        )
        data = read_answer(raw)
        if data is None:
            raise NotesError("Cloud API returned unreadable JSON", stats=stats, raw=raw)
        return data, stats, raw

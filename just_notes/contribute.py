"""Opt-in "Contribute to training data" backend: PII redaction, owner-only HF token storage,
reviewable contribution packaging (no voiceprints ever), HF Hub upload, and share history log."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
from urllib.parse import quote

import httpx
import numpy as np

from .paths import app_data_dir
from .voice_files import read_wav

DEFAULT_HF_API_BASE = "https://huggingface.co"

PLACEHOLDER_NAME = "[NAME]"
PLACEHOLDER_EMAIL = "[EMAIL]"
PLACEHOLDER_PHONE = "[PHONE]"
PLACEHOLDER_NUMBER = "[NUMBER]"

# Biometric / voiceprint keys that must NEVER leave the device or enter contributions/logs.
_FORBIDDEN_BIOMETRIC_KEYS = frozenset({
    "embedding",
    "embeddings",
    "voiceprint",
    "voiceprints",
    "voice_profile",
    "voice_profiles",
    "speaker_embedding",
    "speaker_embeddings",
    "enrolled_emb",
    "campp_embedding",
    "biometric",
    "biometrics",
})

# Generic speaker labels and common words that should not be redacted as personal names.
_GENERIC_SPEAKER_LABELS = frozenset({
    "you",
    "me",
    "speaker",
    "unknown",
    "overlapping speech",
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "not",
    "yes",
    "all",
    "room",
    "call",
    "team",
    "user",
    "host",
    "guest",
    "admin",
})
_ANONYMOUS_SPEAKER_RE = re.compile(r"^(?:[su]\d+|speaker\s*\d+|overlapping speech)$", re.IGNORECASE)

_PLACEHOLDERS_RE = re.compile(r"\[(?:NAME|EMAIL|PHONE|NUMBER)\]")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_NEPALI_MONTHS = (
    r"(?:बैशाख|वैशाख|जेठ|असार|साउन|श्रावण|भदौ|असोज|कात्तिक|कार्तिक|मंसिर|पुस|माघ|फागुन|चैत)"
)
_DATE_PATTERN_STRINGS = (
    # ISO / YYYY-MM-DD or YYYY/MM/DD (Latin and Devanagari)
    r"(?<![A-Za-z0-9_])(?:19|20|21)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?![A-Za-z0-9_])",
    r"(?<![०-९])[०-९]{4}[-/.][०-९]{1,2}[-/.][०-९]{1,2}(?![०-९])",
    # DD/MM/YYYY, MM/DD/YYYY, DD-MM-YYYY, etc.
    r"(?<![A-Za-z0-9_])(?:0?[1-9]|[12]\d|3[01])[-/](?:0?[1-9]|[12]\d|3[01])[-/](?:\d{4}|\d{2})(?![A-Za-z0-9_])",
    r"(?<![०-९])[०-९]{1,2}[-/][०-९]{1,2}[-/][०-९]{2,4}(?![०-९])",
    # Written English dates: "Jan 15, 2026", "15th March 2026", "May 5", "March 2026"
    rf"(?i:\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*(?:19|20)\d{{2}})?\b)",
    rf"(?i:\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS}(?:\s*,?\s*(?:19|20)\d{{2}})?\b)",
    rf"(?i:\b{_MONTHS}\s+(?:19|20)\d{{2}}\b)",
    # Written Nepali dates: "बैशाख १५, २०८३", "१५ गते"
    rf"{_NEPALI_MONTHS}\s+[०-९\d]{{1,2}}(?:\s*,?\s*[०-९\d]{{4}})?",
    r"(?<![०-९\d])[०-९\d]{1,2}\s+गते(?![\w\u0900-\u097F])",
)

# Phone numbers: international (+country), parenthesized area codes, separated groups (>=7 digits), or 10+ digits.
_PHONE_PATTERN_STRINGS = (
    # +CC followed by 7..14 digits with optional spaces/dots/hyphens/parens
    r"(?<![A-Za-z0-9_$€£₹])(?=\+?(?:[\s.()-]*\d){7})(?:\+\d{1,3}[\s.-]?)(?:\(\d{1,4}\)[\s.-]?|\d{1,4}[\s.-]?){2,5}\d{2,4}(?![A-Za-z0-9_])",
    # (XXX) XXX-XXXX or (XX) XXXXXXX
    r"(?<![A-Za-z0-9_$€£₹])(?=(?:[\s.()-]*\d){7})\(\d{2,4}\)[\s.-]?\d{3,4}(?:[\s.-]?\d{3,4})?(?![A-Za-z0-9_])",
    # Separated phone numbers like 555-123-4567, 555.123.4567, 9841-234567, 01-4123456
    r"(?<![A-Za-z0-9_$€£₹-])(?=(?:[\s.-]*\d){7})\d{2,4}[-.\s]\d{3,4}(?:[-.\s]\d{3,4})+(?![A-Za-z0-9_-])",
    r"(?<![A-Za-z0-9_$€£₹-])(?=(?:[\s.-]*\d){7})(?:0\d{1,2}|9[678]\d{2})[-.\s]\d{6,7}(?![A-Za-z0-9_-])",
    # Unseparated 10-12 digit numbers (not preceded by currency)
    r"(?<![A-Za-z0-9_$€£₹,])\d{10,12}(?![A-Za-z0-9_,])",
    # Devanagari phone numbers
    r"(?<![०-९\w])(?=\+?(?:[\s.-]*[०-९]){7})(?:\+[०-९]{1,3}[\s.-]?)?(?:[०-९]{2,4}[\s.-][०-९]{3,4}[\s.-]?[०-९]{3,4}|९[६७८][०-९]{8})(?![०-९\w])",
)

# Standalone numbers, times, currencies, and percentages (not attached to letters like S1, v2, MP3).
_LETTER_BOUNDARY = r"A-Za-z0-9_\u0900-\u0963\u0966-\u097F"
_TIME_PATTERN = (
    rf"(?i:(?<![{_LETTER_BOUNDARY}])(?:[0-2]?\d:[0-5]\d(?::[0-5]\d)?|[०-९]{{1,2}}:[०-९]{{2}})(?:\s*(?:am|pm|a\.m\.|p\.m\.))?(?![{_LETTER_BOUNDARY}]))"
)
_NUMBER_PATTERN = (
    rf"(?i:(?<![{_LETTER_BOUNDARY}])(?:[$€£₹]\s*|\b(?:rs\.\s*|(?:rs|npr|usd|eur)\s+))?-?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?(?:st|nd|rd|th)?(?:\s*%|\s*(?:k|am|pm)\b)?(?![{_LETTER_BOUNDARY}]))"
)
_DEVANAGARI_NUMBER_PATTERN = (
    rf"(?<![{_LETTER_BOUNDARY}])[०-९]+(?:,[०-९]+)*(?:\.[०-९]+)?(?:\s*%)?(?![{_LETTER_BOUNDARY}])"
)

# Word boundary matching store.py for both Latin and Devanagari scripts.
_NAME_WORD_CHARS = r"\w\u0900-\u0963\u0966-\u097F"
_NEPALI_ATTACHED_SUFFIXES = r"(?:ले|को|का|की|लाई|मा|बाट|सँग|सग|जी)?"

_BASE_REDACT_PARTS = (
    f"(?P<PLACEHOLDER>{_PLACEHOLDERS_RE.pattern})",
    f"(?P<EMAIL>{_EMAIL_RE.pattern})",
    f"(?P<DATE>{'|'.join(_DATE_PATTERN_STRINGS)})",
    f"(?P<PHONE>{'|'.join(_PHONE_PATTERN_STRINGS)})",
)
_NUMBER_REDACT_PART = f"(?P<NUMBER>{_TIME_PATTERN}|{_NUMBER_PATTERN}|{_DEVANAGARI_NUMBER_PATTERN})"
_DEFAULT_REDACT_RE = re.compile("|".join((*_BASE_REDACT_PARTS, _NUMBER_REDACT_PART)))


class ContributionError(RuntimeError):
    """Raised when contribution token validation, upload, or remote deletion fails."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _atomic_write_bytes(target: Path, data: bytes, mode: Optional[int] = None) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    if mode is not None:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    else:
        tmp.write_bytes(data)
    tmp.replace(target)
    if mode is not None:
        try:
            os.chmod(target, mode)
        except OSError:
            pass


def _is_generic_label(name: str) -> bool:
    cleaned = (name or "").strip()
    if not cleaned:
        return True
    low = cleaned.lower()
    return low in _GENERIC_SPEAKER_LABELS or bool(_ANONYMOUS_SPEAKER_RE.fullmatch(cleaned))


def _expand_speaker_names(speaker_names: Iterable[str]) -> List[str]:
    candidates: Dict[str, str] = {}
    for raw in speaker_names or ():
        name = " ".join(str(raw or "").split()).strip()
        if not name or _is_generic_label(name):
            continue
        candidates.setdefault(name.lower(), name)
        # Also match individual name parts (len >= 3) when a full name like "Sita Sharma" is provided.
        parts = [p.strip(".,:;!?\"'()[]{}") for p in name.split()]
        if len(parts) > 1:
            for part in parts:
                if len(part) >= 3 and not _is_generic_label(part):
                    candidates.setdefault(part.lower(), part)
    return sorted(candidates.values(), key=len, reverse=True)


def _build_redact_pattern(speaker_names: Iterable[str]) -> re.Pattern:
    names = _expand_speaker_names(speaker_names)
    if not names:
        return _DEFAULT_REDACT_RE

    name_branches: List[str] = []
    dev_names = [n for n in names if re.search(r"[\u0900-\u097F]", n)]
    latin_names = [n for n in names if not re.search(r"[\u0900-\u097F]", n)]
    if dev_names:
        dev_alt = "|".join(re.escape(n) for n in dev_names)
        name_branches.append(
            rf"(?<![{_NAME_WORD_CHARS}])(?:{dev_alt})(?={_NEPALI_ATTACHED_SUFFIXES}(?![{_NAME_WORD_CHARS}]))"
        )
    if latin_names:
        latin_alt = "|".join(re.escape(n) for n in latin_names)
        name_branches.append(
            rf"(?i:(?<![{_NAME_WORD_CHARS}])(?:{latin_alt})(?![{_NAME_WORD_CHARS}]))"
        )
    name_part = f"(?P<NAME>{'|'.join(name_branches)})"
    return re.compile("|".join((*_BASE_REDACT_PARTS, name_part, _NUMBER_REDACT_PART)))


def redact_text(text: str, speaker_names: Iterable[str] = ()) -> str:
    """Replace speaker/known names, emails, phone numbers, and standalone numbers/dates
    with placeholders ([NAME], [EMAIL], [PHONE], [NUMBER]) in a single regex pass."""
    if not text:
        return ""

    pattern = _build_redact_pattern(speaker_names)

    def _replace(m: re.Match) -> str:
        kind = m.lastgroup
        if kind == "PLACEHOLDER":
            return m.group(0)
        if kind == "EMAIL":
            return PLACEHOLDER_EMAIL
        if kind == "PHONE":
            return PLACEHOLDER_PHONE
        if kind == "NAME":
            return PLACEHOLDER_NAME
        return PLACEHOLDER_NUMBER

    return pattern.sub(_replace, str(text))


# ── Owner-only (0600) Hugging Face token storage ──────────────────────────


def contribute_token_path() -> Path:
    return app_data_dir() / "contribute_hf_token"


def load_contribute_token(path: Optional[Path] = None) -> str:
    target = Path(path or contribute_token_path())
    try:
        return target.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_contribute_token(token: str, path: Optional[Path] = None) -> None:
    """Persist the Hugging Face token in a dedicated file with owner-only (0600) permissions."""
    target = Path(path or contribute_token_path())
    cleaned = (token or "").strip()
    if not cleaned:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        return
    _atomic_write_bytes(target, (cleaned + "\n").encode("utf-8"), mode=0o600)


# ── Biometric safety & note packaging ──────────────────────────────────────


def _contains_forbidden_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_BIOMETRIC_KEYS or _contains_forbidden_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_contains_forbidden_key(x) for x in obj)
    return False


def _strip_biometrics(item: dict) -> dict:
    """Return a shallow-sanitized copy with any biometric/voiceprint keys removed."""
    return {k: v for k, v in item.items() if str(k).lower() not in _FORBIDDEN_BIOMETRIC_KEYS}


def _slice_wav_bytes(audio_path: Path, start: float, end: float, cache: Dict[Path, tuple]) -> Optional[bytes]:
    if end <= start or not audio_path.exists():
        return None
    if audio_path not in cache:
        try:
            cache[audio_path] = read_wav(audio_path)
        except Exception:
            cache[audio_path] = None
    loaded = cache[audio_path]
    if loaded is None:
        return None
    samples, sr = loaded
    s = max(0, int(round(start * sr)))
    e = min(len(samples), int(round(end * sr)))
    if e <= s:
        return None
    pcm = (np.clip(samples[s:e], -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _anonymize_speaker(speaker: str, speakers_map: dict, anon_map: Dict[str, str]) -> str:
    raw = str(speaker or "").strip()
    if not raw:
        return "Speaker 1"
    if _ANONYMOUS_SPEAKER_RE.fullmatch(raw):
        return raw
    # If raw matches a known display name or arbitrary non-S# label, assign deterministic Speaker N.
    key = raw.lower()
    if key not in anon_map:
        # Check if raw corresponds to an S# key in speakers_map
        matched_code = None
        for code, display in (speakers_map or {}).items():
            if str(display or "").strip().lower() == key and _ANONYMOUS_SPEAKER_RE.fullmatch(str(code or "").strip()):
                matched_code = str(code).strip()
                break
        anon_map[key] = matched_code or f"Speaker {len(anon_map) + 1}"
    return anon_map[key]


def build_contribution_items(
    note: Optional[dict],
    selected_indices: Optional[Iterable[int]] = None,
    include_audio: bool = False,
    extra_names: Iterable[str] = (),
) -> List[dict]:
    """Build reviewable, redacted contribution items from a note.

    Text-only by default; WAV audio snippets are included only when `include_audio=True`.
    Speaker voiceprints and embeddings are NEVER included.
    """
    if not note:
        return []
    transcript: Sequence[dict] = note.get("transcript") or []
    if not transcript:
        return []

    speakers_map = note.get("speakers") if isinstance(note.get("speakers"), dict) else {}
    speaker_names: List[str] = []
    for val in speakers_map.values():
        if val and not _is_generic_label(str(val)):
            speaker_names.append(str(val))
    for turn in transcript:
        spk = str((turn or {}).get("speaker") or "").strip()
        if spk and not _is_generic_label(spk):
            speaker_names.append(spk)
    for name in extra_names or ():
        if name and not _is_generic_label(str(name)):
            speaker_names.append(str(name))

    if selected_indices is None:
        indices = list(range(len(transcript)))
    else:
        seen = set()
        indices = []
        for idx in selected_indices:
            if isinstance(idx, int) and 0 <= idx < len(transcript) and idx not in seen:
                seen.add(idx)
                indices.append(idx)

    audio_path = Path(note["audio"]) if include_audio and note.get("audio") else None
    wav_cache: Dict[Path, tuple] = {}
    anon_map: Dict[str, str] = {}
    note_id = note.get("id")
    items: List[dict] = []

    for idx in indices:
        turn = transcript[idx] or {}
        raw_text = str(turn.get("text") or "").strip()
        if not raw_text:
            continue
        redacted = redact_text(raw_text, speaker_names=speaker_names).strip()
        if not redacted:
            continue

        start = float(turn.get("start") or 0.0)
        end = float(turn.get("end") or 0.0)
        item: dict = {
            "id": uuid.uuid4().hex,
            "note_id": note_id,
            "index": idx,
            "speaker": _anonymize_speaker(turn.get("speaker", ""), speakers_map, anon_map),
            "text": redacted,
            "lang": str(turn.get("lang") or ""),
            "start": start,
            "end": end,
            "include_audio": bool(include_audio),
        }
        if include_audio and audio_path is not None:
            wav_bytes = _slice_wav_bytes(audio_path, start, end, wav_cache)
            if wav_bytes is not None:
                item["audio_b64"] = base64.b64encode(wav_bytes).decode("ascii")
        items.append(item)

    return items


# ── Share history log & HF Hub API ─────────────────────────────────────────


def shared_contributions_path() -> Path:
    return app_data_dir() / "shared_contributions.json"


def list_shared_items(path: Optional[Path] = None) -> List[dict]:
    target = Path(path or shared_contributions_path())
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        data = data["items"]
    if not isinstance(data, list):
        return []
    return [_strip_biometrics(entry) for entry in data if isinstance(entry, dict)]


def _save_shared_items(items: List[dict], path: Path) -> None:
    sanitized = [_strip_biometrics(entry) for entry in items]
    payload = json.dumps(sanitized, indent=1, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(path, payload)


def record_shared_item(item: dict, path: Optional[Path] = None) -> dict:
    """Append a shared contribution record to `shared_contributions.json` (never storing biometrics)."""
    target = Path(path or shared_contributions_path())
    clean = _strip_biometrics(dict(item))
    clean.setdefault("id", uuid.uuid4().hex)
    clean.setdefault("shared_at", time.time())
    existing = list_shared_items(target)
    # Replace if same id already recorded, else append.
    updated = [entry for entry in existing if entry.get("id") != clean["id"]]
    updated.append(clean)
    _save_shared_items(updated, target)
    return clean


def _validate_repo_id(repo_id: str) -> str:
    cleaned = (repo_id or "").strip().strip("/")
    if not cleaned or ".." in cleaned or any(ch.isspace() for ch in cleaned):
        raise ContributionError("Invalid Hugging Face dataset repository ID.")
    if cleaned.count("/") > 1:
        raise ContributionError("Repository ID must be 'owner/name' or 'name'.")
    return cleaned


def _hf_headers(token: str, content_type: Optional[str] = None) -> Dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def _raise_for_hf_error(resp: httpx.Response, action: str) -> None:
    if resp.status_code < 400:
        return
    detail = ""
    try:
        payload = resp.json()
        detail = payload.get("error") or payload.get("message") or ""
    except Exception:
        detail = (resp.text or "")[:200]
    raise ContributionError(
        f"Hugging Face Hub {action} failed ({resp.status_code}): {detail or resp.reason_phrase}",
        status_code=resp.status_code,
    )


def _ensure_private_dataset_repo(
    http: httpx.Client,
    repo_id: str,
    token: str,
    api_base: str,
) -> None:
    base = api_base.rstrip("/")
    if "/" in repo_id:
        namespace, name = repo_id.split("/", 1)
        body: Dict[str, Any] = {"name": name, "organization": namespace, "type": "dataset", "private": True}
    else:
        body = {"name": repo_id, "type": "dataset", "private": True}

    resp = http.post(f"{base}/api/repos/create", headers=_hf_headers(token, "application/json"), json=body)
    if resp.status_code == 409:
        # Already exists: verify it isn't public if metadata endpoint responds.
        info = http.get(f"{base}/api/datasets/{quote(repo_id, safe='/')}", headers=_hf_headers(token))
        if info.status_code == 200:
            try:
                if info.json().get("private") is False:
                    raise ContributionError(
                        f"Dataset repository '{repo_id}' is public; refusing to upload contributions to a non-private repo."
                    )
            except ValueError:
                pass
        return
    _raise_for_hf_error(resp, "create private dataset repo")


def _hf_commit_ndjson(
    http: httpx.Client,
    repo_id: str,
    token: str,
    api_base: str,
    revision: str,
    operations: List[dict],
    summary: str,
) -> Optional[str]:
    base = api_base.rstrip("/")
    lines = [json.dumps({"key": "header", "value": {"summary": summary}}, ensure_ascii=False)]
    lines.extend(json.dumps(op, ensure_ascii=False) for op in operations)
    body = ("\n".join(lines) + "\n").encode("utf-8")
    url = f"{base}/api/datasets/{quote(repo_id, safe='/')}/commit/{quote(revision, safe='')}"
    resp = http.post(url, headers=_hf_headers(token, "application/x-ndjson"), content=body)
    _raise_for_hf_error(resp, "commit")
    try:
        data = resp.json()
        return data.get("commitOid") or data.get("oid")
    except Exception:
        return None


def _extract_audio_bytes(item: dict) -> Optional[bytes]:
    if isinstance(item.get("audio_bytes"), (bytes, bytearray)):
        return bytes(item["audio_bytes"])
    b64 = item.get("audio_b64")
    if isinstance(b64, str) and b64.strip():
        return base64.b64decode(b64)
    return None


def _run_with_client(client: Optional[httpx.Client], timeout: float, fn: Callable[[httpx.Client], Any]) -> Any:
    if client is not None:
        return fn(client)
    with httpx.Client(timeout=timeout, follow_redirects=True) as owned:
        return fn(owned)


def upload_contributions(
    items: Sequence[dict],
    repo_id: str,
    token: str,
    *,
    include_audio: Optional[bool] = None,
    create_repo: bool = True,
    revision: str = "main",
    api_base: str = DEFAULT_HF_API_BASE,
    client: Optional[httpx.Client] = None,
    history_path: Optional[Path] = None,
    timeout: float = 30.0,
) -> dict:
    """Upload redacted JSONL (and optional WAV clips only if included) to a private HF dataset repo.

    Records every uploaded item in `shared_contributions.json` so the user can inspect or delete it.
    Speaker voiceprints and embeddings are rejected/never uploaded.
    """
    cleaned_repo = _validate_repo_id(repo_id)
    cleaned_token = (token or "").strip()
    if not cleaned_token:
        raise ContributionError("Hugging Face token is required to upload contributions.")

    item_list = list(items or ())
    if not item_list:
        return {
            "repo_id": cleaned_repo,
            "revision": revision,
            "uploaded_count": 0,
            "audio_count": 0,
            "commit_oid": None,
            "items": [],
        }

    operations: List[dict] = []
    pending_records: List[dict] = []
    audio_count = 0

    for raw_item in item_list:
        if _contains_forbidden_key(raw_item):
            raise ContributionError("Refusing to upload biometric voiceprint or embedding data.")

        text = str(raw_item.get("text") or "").strip()
        if not text:
            continue

        item_id = str(raw_item.get("id") or uuid.uuid4().hex)
        allow_audio = (include_audio is not False) and bool(
            raw_item.get("include_audio") if include_audio is None else include_audio
        )
        wav_bytes = _extract_audio_bytes(raw_item) if allow_audio else None

        remote_path = f"data/{item_id}.jsonl"
        audio_remote_path = f"audio/{item_id}.wav" if wav_bytes is not None else None

        jsonl_record = {
            "id": item_id,
            "text": text,
            "lang": str(raw_item.get("lang") or ""),
            "speaker": str(raw_item.get("speaker") or "Speaker 1"),
            "start": float(raw_item.get("start") or 0.0),
            "end": float(raw_item.get("end") or 0.0),
            "consented": True,
            "redacted": True,
            "has_audio": audio_remote_path is not None,
        }
        if audio_remote_path is not None:
            jsonl_record["audio_path"] = audio_remote_path

        jsonl_bytes = (json.dumps(jsonl_record, ensure_ascii=False) + "\n").encode("utf-8")
        operations.append({
            "key": "file",
            "value": {
                "content": base64.b64encode(jsonl_bytes).decode("ascii"),
                "path": remote_path,
                "encoding": "base64",
            },
        })

        if audio_remote_path is not None and wav_bytes is not None:
            operations.append({
                "key": "file",
                "value": {
                    "content": base64.b64encode(wav_bytes).decode("ascii"),
                    "path": audio_remote_path,
                    "encoding": "base64",
                },
            })
            audio_count += 1

        pending_records.append({
            "id": item_id,
            "repo_id": cleaned_repo,
            "revision": revision,
            "remote_path": remote_path,
            "audio_remote_path": audio_remote_path,
            "note_id": raw_item.get("note_id"),
            "speaker": jsonl_record["speaker"],
            "text": text,
            "lang": jsonl_record["lang"],
            "start": jsonl_record["start"],
            "end": jsonl_record["end"],
            "include_audio": audio_remote_path is not None,
        })

    if not operations:
        return {
            "repo_id": cleaned_repo,
            "revision": revision,
            "uploaded_count": 0,
            "audio_count": 0,
            "commit_oid": None,
            "items": [],
        }

    def _do_upload(http: httpx.Client) -> Optional[str]:
        if create_repo:
            _ensure_private_dataset_repo(http, cleaned_repo, cleaned_token, api_base)
        return _hf_commit_ndjson(
            http,
            cleaned_repo,
            cleaned_token,
            api_base,
            revision,
            operations,
            f"Contribute {len(pending_records)} redacted item(s) from Just Notes",
        )

    commit_oid = _run_with_client(client, timeout, _do_upload)

    recorded = []
    for rec in pending_records:
        rec["commit_oid"] = commit_oid
        rec["shared_at"] = time.time()
        recorded.append(record_shared_item(rec, path=history_path))

    return {
        "repo_id": cleaned_repo,
        "revision": revision,
        "uploaded_count": len(recorded),
        "audio_count": audio_count,
        "commit_oid": commit_oid,
        "items": recorded,
    }


def delete_shared_item(
    item_id: str,
    token: Optional[str] = None,
    path: Optional[Path] = None,
    *,
    delete_remote: bool = True,
    api_base: str = DEFAULT_HF_API_BASE,
    revision: Optional[str] = None,
    client: Optional[httpx.Client] = None,
    timeout: float = 30.0,
) -> bool:
    """Delete a shared item remotely from the private HF dataset repo and locally from the log.

    Returns True if the item existed and was deleted, False if `item_id` was not in the log.
    """
    target = Path(path or shared_contributions_path())
    existing = list_shared_items(target)
    match = next((entry for entry in existing if entry.get("id") == item_id), None)
    if match is None:
        return False

    if delete_remote and match.get("repo_id") and match.get("remote_path"):
        auth_token = (token if token is not None else load_contribute_token()).strip()
        if not auth_token:
            raise ContributionError("Hugging Face token is required to delete a remote contribution.")

        others = [entry for entry in existing if entry.get("id") != item_id]
        other_paths = {
            p
            for entry in others
            for p in (entry.get("remote_path"), entry.get("audio_remote_path"))
            if p
        }
        paths_to_delete = [
            p
            for p in (match.get("remote_path"), match.get("audio_remote_path"))
            if p and p not in other_paths
        ]
        if paths_to_delete:
            ops = [{"key": "deletedFile", "value": {"path": p}} for p in paths_to_delete]
            rev = revision or match.get("revision") or "main"
            repo_id = _validate_repo_id(str(match["repo_id"]))
            try:
                _run_with_client(
                    client,
                    timeout,
                    lambda http: _hf_commit_ndjson(
                        http,
                        repo_id,
                        auth_token,
                        api_base,
                        rev,
                        ops,
                        f"Delete shared contribution {item_id}",
                    ),
                )
            except ContributionError as err:
                # 404/422 means the remote file/commit target is already absent; still remove locally.
                if err.status_code not in (404, 422):
                    raise

    remaining = [entry for entry in existing if entry.get("id") != item_id]
    _save_shared_items(remaining, target)
    return True

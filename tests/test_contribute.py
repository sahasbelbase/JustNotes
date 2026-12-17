"""Tests for opt-in training data contribution: PII redaction, 0600 token storage,
voiceprint exclusion, share history log, and mocked HF Hub upload & deletion."""

from __future__ import annotations

import base64
import io
import json
import os
import stat
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from just_notes.contribute import (
    ContributionError,
    build_contribution_items,
    contribute_token_path,
    delete_shared_item,
    list_shared_items,
    load_contribute_token,
    record_shared_item,
    redact_text,
    save_contribute_token,
    shared_contributions_path,
    upload_contributions,
)


def _write_test_wav(path: Path, duration_sec: float = 4.0, sr: int = 16000) -> Path:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = (samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


# ── 1. PII Redaction ───────────────────────────────────────────────────────


def test_redact_text_replaces_emails_phones_names_numbers_and_dates():
    text = (
        "Hi Sita Sharma, please email sita.sharma+work@example.com or call +977-9841234567 "
        "or (555) 234-5678 before 2026-12-17 at 10:30 am. Budget is $50,000 (80% approved)."
    )
    redacted = redact_text(text, speaker_names=("Sita Sharma", "You", "S1"))
    assert "Sita" not in redacted
    assert "Sharma" not in redacted
    assert "sita.sharma" not in redacted
    assert "9841234567" not in redacted
    assert "234-5678" not in redacted
    assert "2026-12-17" not in redacted
    assert "10:30" not in redacted
    assert "50,000" not in redacted
    assert "80%" not in redacted
    assert redacted == (
        "Hi [NAME], please email [EMAIL] or call [PHONE] "
        "or [PHONE] before [NUMBER] at [NUMBER]. Budget is [NUMBER] ([NUMBER] approved)."
    )


def test_redact_text_nepali_names_dates_and_numbers():
    text = "रामले सीतालाई ९८४१२३४५६७ मा फोन गर्यो। १५ गते भित्र ५०% काम सकिन्छ, आराम गर्नुहोस्।"
    redacted = redact_text(text, speaker_names=("राम", "सीता"))
    assert redacted == "[NAME]ले [NAME]लाई [PHONE] मा फोन गर्यो। [NUMBER] भित्र [NUMBER] काम सकिन्छ, आराम गर्नुहोस्।"


def test_redact_text_handles_literal_sentinel_sequences_without_collision():
    text = "Literal \x00P99\x00 and \x00P0\x00 for Ram on 2026-12-17."
    redacted = redact_text(text, speaker_names=("Ram",))
    assert redacted == "Literal \x00P99\x00 and \x00P0\x00 for [NAME] on [NUMBER]."


def test_redact_text_preserves_generic_pronouns_identifiers_and_is_idempotent():
    text = "Thank you, Johnny! Speaker S1 checked v2 on rs232 port on May 5, 2026 and 17/12/2026."
    once = redact_text(text, speaker_names=("John", "You", "S1", "Speaker 1"))
    assert "Thank you, Johnny!" in once
    assert "S1" in once
    assert "v2" in once
    assert "rs232" in once
    assert "May 5, 2026" not in once
    assert "17/12/2026" not in once
    assert redact_text(once, speaker_names=("John", "You", "S1", "Speaker 1")) == once


# ── 2. Owner-only (0600) HF Token Storage ──────────────────────────────────


def test_token_storage_uses_0600_permissions_and_clears_on_empty():
    path = contribute_token_path()
    assert load_contribute_token() == ""
    save_contribute_token("  hf_secret_token_123  ")
    assert path.exists()
    assert load_contribute_token() == "hf_secret_token_123"
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    save_contribute_token("   ")
    assert not path.exists()
    assert load_contribute_token() == ""


# ── 3. Reviewable Items & No Voiceprints Ever Included ─────────────────────


def test_build_contribution_items_text_only_and_never_includes_voiceprints(tmp_path):
    wav = _write_test_wav(tmp_path / "meeting.wav")
    note = {
        "id": 42,
        "title": "Weekly sync with Ram",
        "audio": str(wav),
        "speakers": {"S1": "Ram", "S2": "Sita", "embedding": [0.1, 0.2, 0.3]},
        "voiceprint": [0.9, 0.8],
        "voice_profile": {"embedding": [0.5, 0.6]},
        "transcript": [
            {
                "speaker": "Ram",
                "start": 0.5,
                "end": 1.5,
                "text": "Sita can email ram@company.com by 2026-12-20.",
                "lang": "en",
                "embedding": [0.123, 0.456],
                "voiceprint": "secret-biometric",
            },
            {
                "speaker": "S2",
                "start": 1.5,
                "end": 2.5,
                "text": "Got it, my number is 9841001122.",
                "lang": "en",
                "speaker_embedding": [0.7, 0.8],
            },
        ],
    }

    items = build_contribution_items(note)
    assert len(items) == 2
    serialized = json.dumps(items)
    for forbidden in ("embedding", "voiceprint", "voice_profile", "0.123", "secret-biometric", "ram@company.com", "9841001122"):
        assert forbidden not in serialized

    assert items[0]["speaker"] == "S1"
    assert items[0]["text"] == "[NAME] can email [EMAIL] by [NUMBER]."
    assert items[0]["include_audio"] is False
    assert "audio_b64" not in items[0]
    assert items[1]["speaker"] == "S2"
    assert items[1]["text"] == "Got it, my number is [PHONE]."

    # Selected indices subset
    subset = build_contribution_items(note, selected_indices=[1, 99, 1])
    assert len(subset) == 1
    assert subset[0]["index"] == 1


def test_build_contribution_items_with_audio_slices_wav_without_voiceprints(tmp_path):
    wav = _write_test_wav(tmp_path / "meeting.wav", duration_sec=3.0, sr=16000)
    note = {
        "id": 7,
        "audio": str(wav),
        "speakers": {"S1": "Alice"},
        "transcript": [
            {"speaker": "S1", "start": 0.5, "end": 1.5, "text": "Hello Alice, code is 1234.", "lang": "en"}
        ],
    }

    items = build_contribution_items(note, include_audio=True)
    assert len(items) == 1
    item = items[0]
    assert item["include_audio"] is True
    assert item["text"] == "Hello [NAME], code is [NUMBER]."
    raw_wav = base64.b64decode(item["audio_b64"])
    with wave.open(io.BytesIO(raw_wav), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 16000
        assert w.getnframes() == 16000


# ── 4. Mock Upload, Share History Log & Remote/Local Deletion ──────────────


def _parse_ndjson(content: bytes):
    return [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]


def test_upload_contributions_records_log_and_deletes_remotely_and_locally(tmp_path):
    wav = _write_test_wav(tmp_path / "call.wav", duration_sec=2.5, sr=16000)
    note = {
        "id": 10,
        "audio": str(wav),
        "speakers": {"S1": "Ram", "S2": "Sita"},
        "transcript": [
            {"speaker": "S1", "start": 0.0, "end": 1.0, "text": "Ram owes 500 rupees.", "lang": "en"},
            {"speaker": "S2", "start": 1.0, "end": 2.0, "text": "Call Sita at 9841234567.", "lang": "en"},
        ],
    }
    items = build_contribution_items(note, include_audio=True)
    # User edits one item before upload during review
    items[0]["text"] = "[NAME] owes [NUMBER] [edited]."

    requests_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, str(request.url), dict(request.headers), request.content))
        if request.url.path == "/api/repos/create":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["private"] is True
            assert payload["type"] == "dataset"
            assert payload["name"] == "justnotes-contrib"
            assert payload["organization"] == "alice"
            return httpx.Response(201, json={"url": "https://huggingface.co/datasets/alice/justnotes-contrib"})
        if request.url.path == "/api/datasets/alice/justnotes-contrib/commit/main":
            ops = _parse_ndjson(request.content)
            return httpx.Response(200, json={"commitOid": f"oid-{len(ops)}"})
        return httpx.Response(404, json={"error": "not found"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = upload_contributions(
        items,
        "alice/justnotes-contrib",
        "hf_test_token",
        client=client,
    )

    assert result["uploaded_count"] == 2
    assert result["audio_count"] == 2
    assert result["commit_oid"] == "oid-5"  # header + 2 jsonl + 2 wav

    # Inspect uploaded NDJSON commit payload
    upload_ops = _parse_ndjson(requests_seen[1][3])
    file_ops = [op["value"] for op in upload_ops if op["key"] == "file"]
    paths = {f["path"]: base64.b64decode(f["content"]) for f in file_ops}
    assert any(p.startswith("data/") and p.endswith(".jsonl") for p in paths)
    assert any(p.startswith("audio/") and p.endswith(".wav") for p in paths)

    first_jsonl = json.loads(paths[f"data/{items[0]['id']}.jsonl"].decode("utf-8"))
    assert first_jsonl["text"] == "[NAME] owes [NUMBER] [edited]."
    assert first_jsonl["consented"] is True
    assert first_jsonl["redacted"] is True
    assert first_jsonl["audio_path"] == f"audio/{items[0]['id']}.wav"

    # Share history log was written to app_data_dir()/shared_contributions.json
    assert shared_contributions_path().exists()
    logged = list_shared_items()
    assert len(logged) == 2
    assert {x["id"] for x in logged} == {items[0]["id"], items[1]["id"]}

    # Delete first item remotely & locally
    deleted = delete_shared_item(items[0]["id"], token="hf_test_token", client=client)
    assert deleted is True

    delete_ops = _parse_ndjson(requests_seen[2][3])
    deleted_paths = {op["value"]["path"] for op in delete_ops if op["key"] == "deletedFile"}
    assert deleted_paths == {f"data/{items[0]['id']}.jsonl", f"audio/{items[0]['id']}.wav"}

    remaining = list_shared_items()
    assert [x["id"] for x in remaining] == [items[1]["id"]]
    assert delete_shared_item("nonexistent-id", token="hf_test_token", client=client) is False


def test_upload_contributions_text_only_never_uploads_audio(tmp_path):
    wav = _write_test_wav(tmp_path / "call.wav")
    note = {
        "id": 11,
        "audio": str(wav),
        "transcript": [{"speaker": "S1", "start": 0.0, "end": 1.0, "text": "Hello world 123.", "lang": "en"}],
    }
    items = build_contribution_items(note, include_audio=False)
    committed_ops = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/repos/create":
            return httpx.Response(409, json={"error": "already exists"})
        if request.url.path == "/api/datasets/alice/ds/commit/main":
            committed_ops.extend(_parse_ndjson(request.content))
            return httpx.Response(200, json={"commitOid": "abc123"})
        if request.url.path == "/api/datasets/alice/ds":
            return httpx.Response(200, json={"id": "alice/ds", "private": True})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = upload_contributions(items, "alice/ds", "hf_tok", client=client)
    assert res["uploaded_count"] == 1
    assert res["audio_count"] == 0
    file_paths = [op["value"]["path"] for op in committed_ops if op["key"] == "file"]
    assert len(file_paths) == 1
    assert file_paths[0].endswith(".jsonl")


def test_upload_rejects_public_repo_and_biometric_payloads():
    def public_repo_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/repos/create":
            return httpx.Response(409)
        if request.url.path == "/api/datasets/alice/public-ds":
            return httpx.Response(200, json={"id": "alice/public-ds", "private": False})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(public_repo_handler))
    with pytest.raises(ContributionError, match="public"):
        upload_contributions([{"id": "1", "text": "clean text"}], "alice/public-ds", "hf_tok", client=client)

    with pytest.raises(ContributionError, match="voiceprint|biometric"):
        upload_contributions(
            [{"id": "2", "text": "clean text", "embedding": [0.1, 0.2]}],
            "alice/private-ds",
            "hf_tok",
            client=client,
        )


def test_delete_shared_item_keeps_local_entry_if_remote_delete_fails():
    rec = record_shared_item({
        "id": "item-err",
        "repo_id": "alice/ds",
        "remote_path": "data/item-err.jsonl",
        "text": "hello",
        "embedding": [1.0, 2.0],  # must be stripped from local log too
    })
    assert "embedding" not in rec
    assert "embedding" not in list_shared_items()[0]

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    client = httpx.Client(transport=httpx.MockTransport(fail_handler))
    with pytest.raises(ContributionError):
        delete_shared_item("item-err", token="hf_tok", client=client)

    assert [x["id"] for x in list_shared_items()] == ["item-err"]


@pytest.mark.parametrize("status_code", [404, 422])
def test_delete_shared_item_removes_local_entry_when_remote_already_absent(status_code):
    item_id = f"item-{status_code}"
    record_shared_item({
        "id": item_id,
        "repo_id": "alice/ds",
        "remote_path": f"data/{item_id}.jsonl",
        "text": "hello",
    })

    def absent_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "not found"})

    client = httpx.Client(transport=httpx.MockTransport(absent_handler))
    assert delete_shared_item(item_id, token="hf_tok", client=client) is True
    assert list_shared_items() == []

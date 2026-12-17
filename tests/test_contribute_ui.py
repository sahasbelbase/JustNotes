"""Tests for the opt-in 'Contribute to training data' UI in SettingsPage, NotePage, and ContributeDialog."""

from __future__ import annotations

import json
import os
import stat
import wave
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton

from just_notes import contribute
from just_notes.app.note_view import ContributeDialog, NotePage
from just_notes.app.settings_view import SettingsPage, SharedItemsDialog
from just_notes.settings import Settings
from just_notes.store import Store


class _DummyEngines:
    def get(self):
        return None, None, None

    def names(self):
        return "", ""

    def describe(self, language):
        return ""


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def _write_test_wav(path: Path, duration_sec: float = 2.5, sr: int = 16000) -> Path:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = (samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def _make_store_with_note(tmp_path: Path) -> tuple[Store, int, Path]:
    wav = _write_test_wav(tmp_path / "meeting.wav")
    store = Store(tmp_path / "notes.sqlite")
    note_id = store.add(
        "Weekly Sync",
        duration=2.5,
        languages=["en"],
        speakers={"S1": "Ram", "S2": "Sita"},
        audio=str(wav),
        transcript=[
            {"speaker": "S1", "start": 0.0, "end": 1.0, "text": "Hi Sita, email ram.sharma@example.com today.", "lang": "en"},
            {"speaker": "S2", "start": 1.0, "end": 2.0, "text": "Call 9841234567 on 2026-12-17.", "lang": "en"},
        ],
        notes={"summary": "Ram and Sita synced.", "key_points": [], "decisions": [], "action_items": []},
        status="ready",
    )
    return store, note_id, wav


# ── 1. Settings defaults & consent gating ──────────────────────────────────


def test_settings_contribute_defaults_and_legacy_load(tmp_path):
    s = Settings()
    assert s.contribute_enabled is False
    assert s.contribute_consent_confirmed is False
    assert s.contribute_repo_id == ""

    legacy_path = tmp_path / "settings.json"
    legacy_path.write_text(json.dumps({"language": "en"}), encoding="utf-8")
    loaded = Settings.load(legacy_path)
    assert loaded.contribute_enabled is False
    assert loaded.contribute_consent_confirmed is False
    assert loaded.contribute_repo_id == ""


def test_settings_page_training_data_defaults_consent_and_0600_token(qapp):
    settings = Settings()
    page = SettingsPage(settings, _DummyEngines())
    page.show_section("Training data (opt-in)")

    assert not page.contribute_consent_check.isChecked()
    assert not page.contribute_enable_check.isChecked()
    assert not page.contribute_enable_check.isEnabled()

    # Cannot enable before consent is confirmed
    page.contribute_enable_check.setChecked(True)
    assert not page.contribute_enable_check.isChecked()
    assert settings.contribute_enabled is False

    # Confirm consent -> enable checkbox becomes usable
    page.contribute_consent_check.setChecked(True)
    assert settings.contribute_consent_confirmed is True
    assert page.contribute_enable_check.isEnabled()

    page.contribute_enable_check.setChecked(True)
    assert settings.contribute_enabled is True

    # Unchecking consent automatically disables & unchecks contribute_enabled
    page.contribute_consent_check.setChecked(False)
    assert settings.contribute_consent_confirmed is False
    assert settings.contribute_enabled is False
    assert not page.contribute_enable_check.isChecked()
    assert not page.contribute_enable_check.isEnabled()

    # Repo ID & password-masked token saved with 0600 permissions
    page.contribute_repo_edit.setText("SahasBelbase/justnotes-private-data")
    assert settings.contribute_repo_id == "SahasBelbase/justnotes-private-data"

    assert page.contribute_token_edit.echoMode() == QLineEdit.EchoMode.Password
    page.contribute_token_edit.setText("hf_ui_test_token")
    assert contribute.load_contribute_token() == "hf_ui_test_token"
    if os.name == "posix":
        assert stat.S_IMODE(contribute.contribute_token_path().stat().st_mode) == 0o600

    reloaded = Settings.load()
    assert reloaded.contribute_repo_id == "SahasBelbase/justnotes-private-data"
    assert reloaded.contribute_enabled is False


# ── 2. NotePage Contribute button gating ───────────────────────────────────


def test_note_page_contribute_button_requires_opt_in_and_consent(qapp, tmp_path):
    store, note_id, _ = _make_store_with_note(tmp_path)
    try:
        # Off by default
        Settings(contribute_enabled=False, contribute_consent_confirmed=False).save()
        note_page = NotePage(store)
        note_page.show_note(note_id)
        assert note_page.contribute_btn is not None
        assert note_page.contribute_btn.isHidden()
        assert not note_page.contribute_btn.isEnabled()

        # Enabled without consent is still blocked
        Settings(contribute_enabled=True, contribute_consent_confirmed=False).save()
        note_page.refresh()
        assert note_page.contribute_btn.isHidden()
        assert not note_page.contribute_btn.isEnabled()

        # Consent + enabled -> visible & enabled
        Settings(contribute_enabled=True, contribute_consent_confirmed=True).save()
        note_page.refresh()
        assert not note_page.contribute_btn.isHidden()
        assert note_page.contribute_btn.isEnabled()
    finally:
        store.close()


# ── 3. ContributeDialog review, edit, audio warning, and manual upload ─────


def test_contribute_dialog_editable_items_audio_warning_and_upload(qapp, tmp_path, monkeypatch):
    store, note_id, _ = _make_store_with_note(tmp_path)
    try:
        note = store.get(note_id)
        settings = Settings(
            contribute_enabled=True,
            contribute_consent_confirmed=True,
            contribute_repo_id="alice/private-notes",
        )
        contribute.save_contribute_token("hf_secret_123")

        upload_calls = []

        def fake_upload(items, repo_id, token, **kwargs):
            upload_calls.append((list(items), repo_id, token, dict(kwargs)))
            recorded = [contribute.record_shared_item({**it, "repo_id": repo_id}) for it in items]
            return {"uploaded_count": len(recorded), "items": recorded}

        monkeypatch.setattr(contribute, "upload_contributions", fake_upload)

        dlg = ContributeDialog(note, settings=settings)

        # Never uploads automatically on open
        assert upload_calls == []
        assert len(dlg.item_rows) == 2

        # Audio checkbox is unchecked by default with clear warning
        assert not dlg.include_audio_check.isChecked()
        warning_text = dlg.audio_warning_label.text()
        assert "Warning: Audio clips contain the voices of other people in the meeting." in warning_text
        assert "Text-only is recommended." in warning_text

        # Redacted text is pre-populated and editable before upload
        cb0, edit0, _ = dlg.item_rows[0]
        cb1, edit1, _ = dlg.item_rows[1]
        assert "[NAME]" in edit0.toPlainText()
        assert "[EMAIL]" in edit0.toPlainText()
        assert "ram@example.com" not in edit0.toPlainText()
        assert "[PHONE]" in edit1.toPlainText()

        # User edits first item and unchecks second item
        edit0.setPlainText("Hi [NAME], email [EMAIL] [edited manually].")
        cb1.setChecked(False)

        dlg.upload_btn.click()

        assert len(upload_calls) == 1
        sent_items, sent_repo, sent_token, sent_kwargs = upload_calls[0]
        assert sent_repo == "alice/private-notes"
        assert sent_token == "hf_secret_123"
        assert sent_kwargs["include_audio"] is False
        assert len(sent_items) == 1
        assert sent_items[0]["text"] == "Hi [NAME], email [EMAIL] [edited manually]."
        assert sent_items[0]["include_audio"] is False
        assert "audio_b64" not in sent_items[0]

        # Recorded in share log
        logged = contribute.list_shared_items()
        assert len(logged) == 1
        assert logged[0]["text"] == "Hi [NAME], email [EMAIL] [edited manually]."
    finally:
        store.close()


def test_contribute_dialog_include_audio_opt_in_slices_wav(qapp, tmp_path, monkeypatch):
    store, note_id, _ = _make_store_with_note(tmp_path)
    try:
        note = store.get(note_id)
        settings = Settings(
            contribute_enabled=True,
            contribute_consent_confirmed=True,
            contribute_repo_id="alice/private-notes",
        )
        contribute.save_contribute_token("hf_secret_123")

        captured = []

        def fake_upload(items, repo_id, token, **kwargs):
            captured.append((list(items), kwargs))
            return {"uploaded_count": len(items), "items": items}

        monkeypatch.setattr(contribute, "upload_contributions", fake_upload)

        dlg = ContributeDialog(note, settings=settings)
        assert not dlg.include_audio_check.isChecked()
        dlg.include_audio_check.setChecked(True)
        dlg.item_rows[1][0].setChecked(False)
        dlg.upload_btn.click()

        assert len(captured) == 1
        items, kwargs = captured[0]
        assert kwargs["include_audio"] is True
        assert len(items) == 1
        assert items[0]["include_audio"] is True
        assert items[0].get("audio_b64")
    finally:
        store.close()


# ── 4. Share log view & deletion UI ────────────────────────────────────────


def test_settings_and_dialog_shared_items_delete_ui(qapp, monkeypatch):
    item1 = contribute.record_shared_item({
        "id": "item-1",
        "repo_id": "alice/private-notes",
        "remote_path": "data/item-1.jsonl",
        "speaker": "S1",
        "text": "First redacted utterance.",
        "include_audio": False,
    })
    item2 = contribute.record_shared_item({
        "id": "item-2",
        "repo_id": "alice/private-notes",
        "remote_path": "data/item-2.jsonl",
        "speaker": "S2",
        "text": "Second redacted utterance.",
        "include_audio": False,
    })

    deleted_ids = []

    def fake_delete(item_id, **kwargs):
        deleted_ids.append(item_id)
        return contribute._save_shared_items(
            [x for x in contribute.list_shared_items() if x.get("id") != item_id],
            contribute.shared_contributions_path(),
        ) or True

    monkeypatch.setattr(contribute, "delete_shared_item", fake_delete)

    page = SettingsPage(Settings(), _DummyEngines())
    page.show_section("Training data (opt-in)")
    assert "2 shared item(s)" in page._shared_summary_label.text()

    dlg = SharedItemsDialog(page)
    delete_buttons = [b for b in dlg.findChildren(QPushButton) if b.text() == "Delete"]
    assert len(delete_buttons) == 2

    btn_for_item1 = next(b for b in delete_buttons if b.property("shared_item_id") == item1["id"])
    btn_for_item1.click()

    assert deleted_ids == [item1["id"]]
    remaining = contribute.list_shared_items()
    assert [x["id"] for x in remaining] == [item2["id"]]

    # Dialog refreshed to only show remaining item
    remaining_buttons = [b for b in dlg.findChildren(QPushButton) if b.text() == "Delete"]
    assert len(remaining_buttons) == 1
    assert remaining_buttons[0].property("shared_item_id") == item2["id"]


def test_shared_items_delete_error_and_dialog_validation(qapp, tmp_path, monkeypatch):
    # Error during delete shows error label without removing item
    item = contribute.record_shared_item({
        "id": "item-err",
        "repo_id": "alice/private-notes",
        "remote_path": "data/item-err.jsonl",
        "speaker": "S1",
        "text": "Protected item.",
        "include_audio": False,
    })

    def fail_delete(item_id, **kwargs):
        raise contribute.ContributionError("Hugging Face token is required to delete a remote contribution.")

    monkeypatch.setattr(contribute, "delete_shared_item", fail_delete)

    dlg = SharedItemsDialog()
    del_btn = next(b for b in dlg.findChildren(QPushButton) if b.property("shared_item_id") == item["id"])
    del_btn.click()

    assert not dlg.error_label.isHidden()
    assert "token is required" in dlg.error_label.text()
    assert len(contribute.list_shared_items()) == 1

    # ContributeDialog validation when repo ID or token is missing
    store, note_id, _ = _make_store_with_note(tmp_path)
    try:
        note = store.get(note_id)
        settings = Settings(contribute_enabled=True, contribute_consent_confirmed=True, contribute_repo_id="")
        cdlg = ContributeDialog(note, settings=settings)
        cdlg.upload_btn.click()
        assert not cdlg.status_label.isHidden()
        assert "repo ID" in cdlg.status_label.text()
    finally:
        store.close()


# ── 5. Bug-fix regressions (#1, #4, #10, #11, #18, #19, #23, #28, #33) ─────


def test_cross_platform_date_formatting_and_recording_throttle(qapp, tmp_path):
    import time as _time
    from just_notes.app.recording import RecordingPage
    from just_notes.app.widgets import when

    old_ts = _time.time() - 86400 * 14
    formatted = when(old_ts)
    assert "%" not in formatted and len(formatted) >= 6

    store = Store(tmp_path / "rec.sqlite")
    try:
        rec = RecordingPage(store, Settings(), _DummyEngines())
        rec.prepare()
        assert rec.title.text().startswith("Meeting ")

        class _StubMic:
            paused = False
            level_db = -30.0
            recent_calls = 0
            full_calls = 0

            def seconds(self):
                return 5.0

            def recent_audio(self, seconds=4.0):
                self.recent_calls += 1
                return np.zeros(int(16000 * seconds), dtype=np.float32)

            def audio(self):
                self.full_calls += 1
                return np.zeros(16000 * 5, dtype=np.float32)

        mic = _StubMic()
        rec.mic = mic
        rec._last_quality_check = 0.0
        rec._check_quality()
        rec._check_quality()  # throttled within 1s
        assert mic.recent_calls == 1
        assert mic.full_calls == 0
    finally:
        store.close()


def test_voice_cloner_sentences_and_stereo_24bit_wav(tmp_path, monkeypatch):
    import io
    from just_notes.audio.voice_cloner import generate_remote, split_text_into_sentences
    from just_notes.audio.voice_profile import VoiceProfile

    parts = split_text_into_sentences("Hello team. Let's ship today! धन्यवाद।")
    assert len(parts) >= 1

    ref_wav = _write_test_wav(tmp_path / "en.wav", duration_sec=1.0, sr=24000)
    prof = VoiceProfile(
        name="Test",
        updated="2026-12-17T00:00:00",
        embedding=[0.0] * 512,
        consistency=0.9,
        threshold=0.6,
        clips={"en": "en.wav"},
    )
    monkeypatch.setattr(prof, "clip_path", lambda _pid: ref_wav)

    # Stereo 24-bit WAV payload
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(24000)
        # 100 stereo frames * 2 channels * 3 bytes = 600 bytes
        w.writeframes(b"\x00\x10\x20" * 200)
    wav_bytes = buf.getvalue()

    class _Resp:
        status = 200
        headers = {"Content-Type": "audio/wav"}

        def __init__(self):
            self._s = io.BytesIO(wav_bytes)

        def read(self, n=-1):
            return self._s.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=90.0: _Resp())
    audio, err = generate_remote("https://example.trycloudflare.com", "Hello world.", lang="en", profile=prof, use_cache=False)
    assert err is None
    assert audio is not None and audio.ndim == 1 and len(audio) == 100


def test_tts_dispatch_finish_from_worker_thread(qapp):
    import threading
    from just_notes.audio.tts import SpeechSynthesizer

    synth = SpeechSynthesizer()
    called = threading.Event()
    threads = []

    def _cb():
        threads.append(threading.current_thread())
        called.set()

    t = threading.Thread(target=lambda: synth._dispatch_finish(_cb))
    t.start()
    t.join(timeout=2.0)

    for _ in range(50):
        qapp.processEvents()
        if called.is_set():
            break
    assert called.is_set()
    assert threads[0] is threading.main_thread()


def test_enroll_dialogs_stop_mic_on_reject(qapp):
    from just_notes.app.voice_enroll_dialog import QuickEnrollDialog, TeamEnrollDialog

    class _FakeMic:
        def __init__(self):
            self.stopped = False

        def stop(self):
            self.stopped = True
            return np.zeros(1600, dtype=np.float32)

    for cls in (TeamEnrollDialog, QuickEnrollDialog):
        dlg = cls()
        fake_mic = _FakeMic()
        dlg.mic = fake_mic
        dlg.is_recording = True
        dlg.timer.start()
        dlg.reject()
        assert fake_mic.stopped is True
        assert dlg.is_recording is False
        assert not dlg.timer.isActive()


def test_note_page_cloud_footer_deferred_rename_and_theme_check_svg(qapp, tmp_path):
    from just_notes.app.theme import ThemeManager

    for is_dark in (False, True):
        qss = ThemeManager.get_stylesheet(is_dark)
        assert "just_notes/assets/check.svg" not in qss

    store, note_id, _ = _make_store_with_note(tmp_path)
    try:
        store.update(note_id, notes_model="gpt-4o-mini")
        page = NotePage(store)
        page.show_note(note_id)
        all_labels = " ".join(lbl.text() for lbl in page.findChildren(type(page._speaker_inputs["S1"]).__mro__[1]) if hasattr(lbl, "text"))
        from PySide6.QtWidgets import QLabel
        label_texts = [l.text() for l in page.findChildren(QLabel)]
        assert any("Written using gpt-4o-mini." in t for t in label_texts)
        assert not any("Written on this Mac by gpt-4o-mini" in t for t in label_texts)

        # Deferred refresh on speaker rename keeps widget valid during editingFinished
        edit = page._speaker_inputs["S1"]
        edit.setText("Aarav")
        edit.editingFinished.emit()
        qapp.processEvents()
        assert store.get(note_id)["speakers"]["S1"] == "Aarav"
    finally:
        store.close()

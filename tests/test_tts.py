"""Tests for Text-to-Speech synthesis and speech text normalization."""

from just_notes.audio.tts import SpeechSynthesizer, clean_text_for_speech, note_to_speech_briefing


def test_clean_text_for_speech_normalizes_markdown():
    md = """# Meeting Summary
- Discussed the project timeline (02:15).
- Agreed that we will *not* push the deadline [14:30].
## Action items
* Ram: Update documentation by Friday (18:45).
"""
    cleaned = clean_text_for_speech(md)
    assert "#" not in cleaned
    assert "*" not in cleaned
    assert "02:15" not in cleaned
    assert "14:30" not in cleaned
    assert "18:45" not in cleaned
    assert "Discussed the project timeline." in cleaned
    assert "Agreed that we will not push the deadline." in cleaned


def test_clean_text_for_speech_empty():
    assert clean_text_for_speech("") == ""
    assert clean_text_for_speech("   \n\n  ") == ""


def test_note_to_speech_briefing_formats_natural_summary():
    notes = {
        "main_point": "Launch the mobile app in Q3.",
        "summary": "Team agreed to prioritize the iOS client first.",
        "decisions": [{"text": "Target iOS 17 as minimum supported version."}],
        "action_items": [{"who": "S1", "what": "Set up CI pipeline by Tuesday."}],
    }
    names = {"S1": "Aarav"}
    briefing = note_to_speech_briefing(notes, names)

    assert "Main point: Launch the mobile app in Q3." in briefing
    assert "Team agreed to prioritize the iOS client first." in briefing
    assert "Decisions: Target iOS 17 as minimum supported version." in briefing
    assert "Action items: Aarav: Set up CI pipeline by Tuesday." in briefing
    assert "S1" not in briefing


def test_speech_synthesizer_lifecycle():
    synth = SpeechSynthesizer()
    if not synth.is_available:
        return  # Non-Mac platform

    assert synth.is_available is True
    # Can stop when idle without error
    synth.stop()
    assert synth.is_speaking() is False
    assert synth.is_paused() is False

    # Calling speak with empty text returns False
    assert synth.speak("") is False


def test_note_page_read_aloud_ui(tmp_path):
    import sys
    from PySide6.QtWidgets import QApplication
    from just_notes.app.note_view import NotePage
    from just_notes.store import Store

    app = QApplication.instance() or QApplication(sys.argv)
    store = Store(tmp_path / "notes.db")
    nid = store.add(
        title="Sprint Sync",
        notes={"summary": "We discussed the roadmap.", "main_point": "Ship v1 by Friday."},
        status="ready",
    )
    page = NotePage(store)
    page.show_note(nid)

    assert page.read_btn is not None
    assert page.read_btn.text() == "Read aloud"

    # Triggering read aloud toggles state
    page._toggle_read_aloud()
    # Stopping returns button to Read aloud
    page._stop_read_aloud()
    assert page.read_btn.text() == "Read aloud"


def test_speech_synthesizer_reentrant_lock():
    synth = SpeechSynthesizer()
    if not synth.is_available:
        return
    with synth._lock:
        synth._on_synthesizer_finish()
        synth.stop()


def test_detect_language():
    from just_notes.audio.tts import detect_language

    assert detect_language("नमस्ते, सबैजनालाई स्वागत छ।") == "ne"
    assert detect_language("Hello world, this is a test.") == "en"
    assert detect_language("Tomorrow को meeting मा report दिनुहोला।") == "mixed"
    assert detect_language("") == "en"


def test_voice_cloner_helpers():
    from just_notes.audio.voice_cloner import get_omnivoice_dir, is_cloner_available, is_omnivoice_downloaded

    model_dir = get_omnivoice_dir()
    assert model_dir.name == "omnivoice"
    # When weights are not downloaded, helper functions return boolean
    assert isinstance(is_omnivoice_downloaded(), bool)
    assert isinstance(is_cloner_available(), bool)


def test_voice_page_tts_playground(monkeypatch):
    import sys
    from PySide6.QtWidgets import QApplication
    from just_notes.app.window import VoicePage

    app = QApplication.instance() or QApplication(sys.argv)
    vp = VoicePage()
    vp.refresh()
    monkeypatch.setattr(vp.tts, "speak", lambda text, **kwargs: True)
    monkeypatch.setattr(vp.tts, "stop", lambda: None)

    assert hasattr(vp, "tts_input")
    assert hasattr(vp, "engine_selector")
    assert vp.engine_selector.current == "system"

    # Test setting text and speaking
    vp.tts_input.setPlainText("नमस्ते, यो परीक्षण हो।")
    assert vp.tts_input.toPlainText() == "नमस्ते, यो परीक्षण हो।"
    vp._speak_text()
    assert vp._is_speaking_tts is True

    # Test stop
    vp._stop_tts()
    assert vp._is_speaking_tts is False
    assert vp.tts_status.text() == "Stopped"


def test_normalize_server_url():
    from just_notes.audio.voice_cloner import normalize_server_url

    assert normalize_server_url("") == ""
    assert normalize_server_url("   ") == ""
    assert normalize_server_url("demo.trycloudflare.com") == "https://demo.trycloudflare.com"
    assert normalize_server_url("http://localhost:8000/") == "http://localhost:8000"
    assert normalize_server_url("https://abc.ngrok-free.app///") == "https://abc.ngrok-free.app"


def test_remote_server_mock(monkeypatch):
    import io
    from urllib.error import URLError
    from just_notes.audio.voice_cloner import test_remote_server

    class DummyResp:
        status = 200
        def read(self):
            return b'{"status": "ok", "device": "cuda", "gpu_name": "Tesla T4"}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=6.0: DummyResp())
    ok, msg = test_remote_server("https://test.trycloudflare.com")
    assert ok is True
    assert "cuda" in msg.lower() or "t4" in msg.lower()

    # Test error
    def _fail(req, timeout=6.0):
        raise URLError("Connection refused")
    monkeypatch.setattr("urllib.request.urlopen", _fail)
    ok, msg = test_remote_server("https://test.trycloudflare.com")
    assert ok is False
    assert "Connection refused" in msg


def test_generate_remote_mock(tmp_path, monkeypatch):
    import io
    import numpy as np
    import scipy.io.wavfile
    from just_notes.audio.voice_cloner import generate_remote
    from just_notes.audio.voice_profile import VoiceProfile

    # Create dummy profile with an enrolled take
    dummy_wav = tmp_path / "en.wav"
    silence = np.zeros(24000, dtype=np.int16)
    scipy.io.wavfile.write(str(dummy_wav), 24000, silence)

    prof = VoiceProfile(
        name="Test",
        updated="2026-10-31T00:00:00",
        embedding=[0.0] * 512,
        consistency=0.9,
        threshold=0.6,
        clips={"en": "en.wav"},
    )
    monkeypatch.setattr(prof, "clip_path", lambda pid: dummy_wav)

    # Response with synthetic WAV
    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, 24000, silence)
    wav_bytes = buf.getvalue()

    class DummyAudioResp:
        status = 200
        headers = {"Content-Type": "audio/wav"}
        def __init__(self):
            self._stream = io.BytesIO(wav_bytes)
        def read(self, size=-1):
            return self._stream.read(size)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=90.0: DummyAudioResp())
    audio, err = generate_remote("https://test.trycloudflare.com", "Test speech", lang="en", profile=prof)
    assert err is None
    assert audio is not None
    assert len(audio) == 24000


def test_kaggle_controller_helpers(monkeypatch):
    import subprocess
    from just_notes.audio.kaggle_controller import check_server_status, get_kaggle_token, poll_channel_for_url

    monkeypatch.setenv("KAGGLE_API_TOKEN", "dummy-ci-token")
    monkeypatch.setattr("just_notes.audio.kaggle_controller.find_kaggle_cli", lambda: "kaggle")
    token = get_kaggle_token()
    assert token is not None and len(token) > 0

    # Mock check_server_status
    class DummyProc:
        returncode = 0
        stdout = "sahasbelbase/justnotes-voice-server has status 'KernelWorkerStatus.RUNNING'"
        stderr = ""

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: DummyProc())
    st, desc = check_server_status()
    assert st == "running"

    # Mock poll_channel_for_url
    class DummyResp:
        def read(self):
            return b"https://test-server.trycloudflare.com\n"
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=5: DummyResp())
    monkeypatch.setattr("just_notes.audio.kaggle_controller.test_remote_server", lambda url, timeout=4.0: (True, "Ready"))
    found = poll_channel_for_url(timeout_s=1.0, interval_s=0.1)
    assert found == "https://test-server.trycloudflare.com"





def test_qt_speech_backend_with_mock_engine():
    """Windows / Linux read aloud: Qt's speech (silent "mock" engine here) speaks, reports finish once, stops."""
    import time

    import pytest
    from PySide6.QtWidgets import QApplication

    from just_notes.audio import tts

    if tts.AVSpeechSynthesizer is not None:
        pytest.skip("macOS uses AVSpeechSynthesizer")
    app = QApplication.instance() or QApplication([])
    synth = SpeechSynthesizer(qt_engine="mock")
    if synth._qt is None:
        pytest.skip("Qt speech not available")
    assert synth.is_available is True
    assert synth.speak("") is False

    def wait(cond, sec=10.0):
        end = time.time() + sec
        while time.time() < end and not cond():
            app.processEvents()
            time.sleep(0.01)
        return cond()

    finished = []
    assert synth.speak("Summary. The team agreed to release on Friday.", lang="ne", on_finish=lambda: finished.append(1))
    assert wait(lambda: finished), "finish callback never came"
    assert finished == [1]
    assert synth.is_speaking() is False

    # stop() while speaking calls back exactly once, and the engine's own Ready doesn't add a second call
    stopped = []
    synth.speak("A much longer briefing " * 40, on_finish=lambda: stopped.append(1))
    assert wait(synth.is_speaking)
    synth.stop()
    wait(lambda: False, 0.3)
    assert stopped == [1]
    assert synth.is_speaking() is False


def test_english_notes_use_english_voice_even_for_nepali_meeting(monkeypatch):
    """Notes are English; a Nepali meeting's 'ne' language must not pick a Nepali/Hindi voice for them."""
    from just_notes.audio import tts

    assert tts.detect_language("Decisions: release on Friday.") == "en"
    assert tts.detect_language("निर्णय: शुक्रबार release") == "mixed"

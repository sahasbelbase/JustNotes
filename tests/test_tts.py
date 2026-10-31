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


def test_voice_page_tts_playground():
    import sys
    from PySide6.QtWidgets import QApplication
    from just_notes.app.window import VoicePage

    app = QApplication.instance() or QApplication(sys.argv)
    vp = VoicePage()
    vp.refresh()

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


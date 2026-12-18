"""Models come from Just Notes' own folder first, then Just Talk's (read only)."""

import sys

from just_notes import paths


def test_own_models_win_then_just_talks_then_own_folder_for_downloads(tmp_path):
    own, jt = paths.models_dir(), paths.just_talk_models_dir()
    if sys.platform == "darwin":
        assert own == tmp_path / "Library" / "Application Support" / "JustNotes" / "models"
        assert jt == tmp_path / "Library" / "Application Support" / "JustTalk" / "models"
    elif sys.platform == "win32":
        assert own == tmp_path / "AppData" / "JustNotes" / "models"
        assert jt == tmp_path / "AppData" / "JustTalk" / "models"
    else:
        assert own == tmp_path / ".local" / "share" / "JustNotes" / "models"
        assert jt == tmp_path / ".local" / "share" / "JustTalk" / "models"

    assert paths.model_home("kriti-onnx-v1") == own  # nowhere yet: it would be downloaded here
    (jt / "kriti-onnx-v1").mkdir(parents=True)
    assert paths.model_home("kriti-onnx-v1") == jt   # Just Talk already has it: no second download
    (own / "kriti-onnx-v1").mkdir(parents=True)
    assert paths.model_home("kriti-onnx-v1") == own


def test_speaker_model_is_found_in_just_talks_folder(tmp_path):
    from just_notes.audio.speaker_recognizer import SpeakerRecognizer

    model = paths.just_talk_models_dir() / "wespeaker" / "voxceleb_CAM++.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    assert SpeakerRecognizer()._model_path == str(model)

"""Tests never touch the developer's real app data (Just Notes' or Just Talk's): HOME/USERPROFILE/APPDATA
point at a temporary folder for every test."""

import pytest


@pytest.fixture(autouse=True)
def _no_real_app_data(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData"))
    monkeypatch.setenv("JUSTNOTES_LAB", str(tmp_path / "JustNotes-lab"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("JUSTNOTES_TTS_ENGINE", "mock")  # read aloud on Windows/Linux: Qt's silent engine

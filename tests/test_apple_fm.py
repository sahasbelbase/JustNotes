"""Tests for Apple Foundation Models integration."""

from just_notes.notes.apple_fm import APPLE_MODEL_NAME, get_apple_fm_bin, is_apple_fm_available


def test_apple_fm_detection():
    bin_path = get_apple_fm_bin()
    avail = is_apple_fm_available()
    assert isinstance(avail, bool)
    if avail:
        assert bin_path is not None
        assert bin_path.exists()

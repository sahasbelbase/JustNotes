"""WAV files in 16- and 24-bit, mono or stereo, read the same way."""

import wave

import numpy as np

from just_notes.voice_files import read_wav
from lab.recorder.server import save_wav


def test_24_bit_and_16_bit_stereo_files_read_back(tmp_path):
    a = np.array([0.0, 0.5, -0.5, 0.25], np.float32)
    save_wav(tmp_path / "a.wav", a, 48000)
    back, sr = read_wav(tmp_path / "a.wav")
    assert sr == 48000 and np.allclose(back, a, atol=1e-6)
    with wave.open(str(tmp_path / "b.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.array([[0.5, 0.5], [-0.5, -0.5]]) * 2 ** 15).astype("<i2").tobytes())
    back, sr = read_wav(tmp_path / "b.wav")
    assert sr == 16000 and np.allclose(back, [0.5, -0.5], atol=1e-4)

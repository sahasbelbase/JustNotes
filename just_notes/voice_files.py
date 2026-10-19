"""Reading WAV files of any common sample width (the record page writes 24-bit, the app 16-bit)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def read_wav(path: Path) -> tuple:
    """(mono float32 samples in -1..1, sample rate)."""
    with wave.open(str(path)) as w:
        sr, n, width, channels = w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        audio = (np.pad(b, ((0, 0), (1, 0))).view("<i4").ravel() >> 8) / 2 ** 23
    elif width == 2:
        audio = np.frombuffer(raw, "<i2") / 2 ** 15
    elif width == 4:
        audio = np.frombuffer(raw, "<i4") / 2 ** 31
    else:
        audio = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(1)
    return audio.astype(np.float32), sr

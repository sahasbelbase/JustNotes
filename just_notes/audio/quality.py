"""Live audio quality checks for in-room meetings (too quiet, too noisy, or clipping)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class AudioQuality:
    status: str  # "ok" | "quiet" | "noisy" | "clipping"
    message: str
    rms_db: float
    noise_db: float
    snr_db: float
    peak: float


def assess_audio_quality(audio: np.ndarray, sr: int = SAMPLE_RATE) -> AudioQuality:
    """Assess a recent window (e.g. 3-5 seconds) of 16 kHz mono audio."""
    if audio is None or len(audio) < int(0.5 * sr):
        return AudioQuality("ok", "Sound is good", -30.0, -60.0, 30.0, 0.0)

    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    frame_len = max(1, int(sr * 0.02))  # 20 ms frames
    n_frames = len(arr) // frame_len
    if n_frames < 5:
        rms = float(np.sqrt(np.mean(np.square(arr)) + 1e-12))
        db = float(20 * np.log10(rms + 1e-9))
        return AudioQuality("ok", "Sound is good", db, db, 0.0, peak)

    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    noise_rms = float(np.percentile(frame_rms, 15))
    speech_rms = float(np.percentile(frame_rms, 90))
    noise_db = float(20 * np.log10(noise_rms + 1e-9))
    speech_db = float(20 * np.log10(speech_rms + 1e-9))
    snr_db = speech_db - noise_db

    if peak >= 0.98:
        return AudioQuality(
            "clipping",
            "Audio is clipping — move slightly back from the microphone.",
            speech_db,
            noise_db,
            snr_db,
            peak,
        )

    if speech_db < -45.0:
        return AudioQuality(
            "quiet",
            "Audio is too quiet — move the laptop closer to the speakers.",
            speech_db,
            noise_db,
            snr_db,
            peak,
        )

    if noise_db > -28.0 or (snr_db < 9.0 and noise_db > -42.0):
        return AudioQuality(
            "noisy",
            "Background noise is high — move the laptop closer or reduce room noise.",
            speech_db,
            noise_db,
            snr_db,
            peak,
        )

    return AudioQuality("ok", "Sound is good", speech_db, noise_db, snr_db, peak)

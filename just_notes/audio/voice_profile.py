"""User voice profile: 3-clip enrollment (English, Nepali, mixed), CAM++ embedding, and audio cleaning.

Enrolling takes ~30 seconds. The resulting profile serves three purposes:
1. Speaker Diarization: Just Notes tags "Me" automatically in meeting transcripts.
2. Read Aloud: Provides reference clips for zero-shot voice generation (OmniVoice).
3. Interoperability: Shared format stored in application data, readable by both Just Notes and Just Talk.
"""

from __future__ import annotations

import json
import shutil
import time
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..paths import app_data_dir, _support_dir
from .speaker_recognizer import SpeakerRecognizer

SAMPLE_RATE = 16000
MIN_AUDIO_SECONDS = 1.2
MIN_CONSISTENCY = 0.50
DEFAULT_MATCH_THRESHOLD = 0.60

ENROLLMENT_PHRASES = [
    {
        "id": "en",
        "lang": "en",
        "title": "1. English",
        "text": "The quick brown fox jumps over the lazy dog, and I am testing my microphone.",
    },
    {
        "id": "ne",
        "lang": "ne",
        "title": "2. नेपाली",
        "text": "म सहस हुँ, यो मेरो आवाज हो र म Just Notes चलाउँदै छु।",
    },
    {
        "id": "mixed",
        "lang": "mixed",
        "title": "3. Mixed",
        "text": "Tomorrow's meeting is at ten, so please मलाई report पठाइदिनुहोस्।",
    },
]


def voice_profile_dir() -> Path:
    return app_data_dir() / "voice_profile"


def just_talk_voice_profile_dir() -> Path:
    return _support_dir("JustTalk") / "voice_profile"


def clean_take_audio(audio: np.ndarray, sr: int = SAMPLE_RATE, fade_ms: int = 40) -> np.ndarray:
    """
    Trim silence and edge artifacts (such as mouse/space-key clicks) and apply a smooth fade in/out.
    """
    if len(audio) == 0:
        return audio.astype(np.float32)

    frame_len = int(sr * 0.02)  # 20 ms frames
    if len(audio) < frame_len * 2:
        return audio.astype(np.float32)

    num_frames = len(audio) // frame_len
    frames = audio[:num_frames * frame_len].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    max_rms = float(np.max(rms))
    if max_rms < 1e-4:
        return audio.astype(np.float32)

    # Threshold at 5% of peak RMS or -36 dB
    thresh = max(max_rms * 0.05, 0.004)
    active = np.where(rms > thresh)[0]
    if len(active) == 0:
        return audio.astype(np.float32)

    # Pad 80ms around speech to avoid cutting off soft consonants
    pad = int(0.08 * sr // frame_len)
    start_frame = max(0, active[0] - pad)
    end_frame = min(num_frames, active[-1] + pad + 1)

    start_idx = start_frame * frame_len
    end_idx = min(len(audio), end_frame * frame_len)
    trimmed = audio[start_idx:end_idx].copy().astype(np.float32)

    # Smooth fade in and fade out
    fade_len = min(int(sr * fade_ms / 1000), len(trimmed) // 4)
    if fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        trimmed[:fade_len] *= fade_in
        trimmed[-fade_len:] *= fade_out

    return trimmed


def write_take_wav(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Save 16-bit mono WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1 - 2 ** -15) * 2 ** 15).astype("<i2").tobytes())


def read_take_wav(path: Path) -> Optional[np.ndarray]:
    """Read 16-bit mono WAV into float32 array [-1.0, 1.0]."""
    if not Path(path).exists():
        return None
    try:
        with wave.open(str(path), "rb") as w:
            n_frames = w.getnframes()
            data = w.readframes(n_frames)
            raw = np.frombuffer(data, dtype="<i2").astype(np.float32)
            return raw / (2 ** 15)
    except Exception:
        return None


@dataclass
class VoiceProfile:
    name: str = "Me"
    version: int = 1
    updated: str = ""
    consistency: float = 0.0
    threshold: float = DEFAULT_MATCH_THRESHOLD
    embedding: List[float] = field(default_factory=list)
    clips: Dict[str, str] = field(default_factory=dict)  # phrase id -> relative file path

    def clip_path(self, phrase_id: str) -> Optional[Path]:
        rel = self.clips.get(phrase_id)
        if not rel:
            return None
        for base in [voice_profile_dir(), just_talk_voice_profile_dir()]:
            p = base / rel
            if p.exists():
                return p
        return None

    @property
    def embedding_array(self) -> Optional[np.ndarray]:
        if not self.embedding:
            return None
        arr = np.array(self.embedding, dtype=np.float32)
        norm = np.linalg.norm(arr)
        return (arr / norm) if norm > 1e-6 else arr

    def save(self, base_dir: Optional[Path] = None) -> None:
        base = base_dir or voice_profile_dir()
        base.mkdir(parents=True, exist_ok=True)
        self.updated = datetime.now().isoformat(timespec="seconds")
        data = asdict(self)
        tmp = base / "profile.json.tmp"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(base / "profile.json")

    @classmethod
    def load(cls, base_dir: Optional[Path] = None) -> Optional["VoiceProfile"]:
        bases = [base_dir] if base_dir else [voice_profile_dir(), just_talk_voice_profile_dir()]
        for base in bases:
            p = base / "profile.json"
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    if "embedding" in d and isinstance(d["embedding"], list):
                        return cls(
                            name=d.get("name", "Me"),
                            version=d.get("version", 1),
                            updated=d.get("updated", ""),
                            consistency=float(d.get("consistency", 1.0)),
                            threshold=float(d.get("threshold", DEFAULT_MATCH_THRESHOLD)),
                            embedding=d["embedding"],
                            clips=d.get("clips", {}),
                        )
                except Exception:
                    continue

        # If not found in JSON files, check Just Talk's sqlite database (read-only)
        if not base_dir:
            jt_db = _support_dir("JustTalk") / "history.db"
            if jt_db.exists():
                try:
                    import sqlite3

                    con = sqlite3.connect(f"file:{jt_db}?mode=ro", uri=True)
                    cur = con.cursor()
                    row = cur.execute(
                        "SELECT name, created_at, embedding, threshold FROM voice_profiles WHERE name = 'Me' ORDER BY created_at DESC LIMIT 1"
                    ).fetchone()
                    con.close()
                    if row:
                        name, created_at, blob, thresh = row
                        arr = np.frombuffer(blob, dtype=np.float32)
                        if len(arr) == 512:
                            return cls(
                                name=name,
                                version=1,
                                updated=str(created_at),
                                consistency=1.0,
                                threshold=float(thresh) if thresh else DEFAULT_MATCH_THRESHOLD,
                                embedding=arr.tolist(),
                                clips={},
                            )
                except Exception:
                    pass

        return None

    @classmethod
    def delete(cls, base_dir: Optional[Path] = None) -> None:
        base = base_dir or voice_profile_dir()
        if base.exists():
            shutil.rmtree(base, ignore_errors=True)


def build_voice_profile(
    name: str,
    takes: Dict[str, np.ndarray],
    recognizer: SpeakerRecognizer,
    base_dir: Optional[Path] = None,
) -> Tuple[Optional[VoiceProfile], str]:
    """
    Given the 3 enrollment takes {"en": audio, "ne": audio, "mixed": audio},
    verifies audio quality, cleans clicks, extracts CAM++ embeddings,
    calculates consistency, and saves clips and profile.json.
    """
    base = base_dir or voice_profile_dir()
    clips_dir = base / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    cleaned_takes: Dict[str, np.ndarray] = {}
    embeddings: List[np.ndarray] = []
    saved_clips: Dict[str, str] = {}

    for phrase in ENROLLMENT_PHRASES:
        pid = phrase["id"]
        raw = takes.get(pid)
        if raw is None or len(raw) < int(SAMPLE_RATE * MIN_AUDIO_SECONDS):
            return None, f"Phrase '{phrase['title']}' is too short (needs at least {MIN_AUDIO_SECONDS} s of speech)."

        clean = clean_take_audio(raw, sr=SAMPLE_RATE)
        if len(clean) < int(SAMPLE_RATE * MIN_AUDIO_SECONDS):
            return None, f"Phrase '{phrase['title']}' has too little voiced speech."

        emb = recognizer.extract_embedding(clean)
        if emb is None:
            return None, f"Could not extract voice features for '{phrase['title']}'."

        cleaned_takes[pid] = clean
        embeddings.append(emb)

        # Save audio clip
        clip_path = clips_dir / f"{pid}.wav"
        write_take_wav(clip_path, clean, sr=SAMPLE_RATE)
        saved_clips[pid] = str(clip_path.relative_to(base))

    # Pairwise cosine similarities
    sims = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = float(np.dot(embeddings[i], embeddings[j]))
            sims.append(sim)

    consistency = round(float(np.min(sims)), 3)
    if consistency < MIN_CONSISTENCY:
        return None, (
            f"Recordings did not sound alike (consistency {consistency:.2f}, needs >= {MIN_CONSISTENCY:.2f}). "
            "Please record in a quieter space and keep the same distance from the mic."
        )

    # Average and normalize embedding
    mean_emb = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean_emb)
    final_emb = (mean_emb / norm).astype(np.float32)

    profile = VoiceProfile(
        name=name.strip() or "Me",
        version=1,
        consistency=consistency,
        threshold=DEFAULT_MATCH_THRESHOLD,
        embedding=final_emb.tolist(),
        clips=saved_clips,
    )
    profile.save(base)
    return profile, ""

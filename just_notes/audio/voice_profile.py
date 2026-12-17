"""User voice profile: 3-clip enrollment (English, Nepali, mixed), CAM++ embedding, and audio cleaning.

Enrolling takes ~30 seconds. The resulting profile serves three purposes:
1. Speaker Diarization: Just Notes tags "Me" automatically in meeting transcripts.
2. Read Aloud: Provides reference clips for zero-shot voice generation (OmniVoice).
3. Interoperability: Shared format stored in application data, readable by both Just Notes and Just Talk.
"""

from __future__ import annotations

import json
import shutil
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


def team_voiceprints_dir() -> Path:
    return app_data_dir() / "voice_profiles"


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
    """Read WAV (any common bit depth/channels) into 16 kHz mono float32 array [-1.0, 1.0]."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        from math import gcd

        from ..voice_files import read_wav

        audio, sr = read_wav(p)
        if sr != SAMPLE_RATE and len(audio) > 0:
            from scipy.signal import resample_poly

            g = gcd(SAMPLE_RATE, sr)
            audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
        return audio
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
        rel_path = Path(rel)
        if rel_path.is_absolute():
            return None
        for base in [voice_profile_dir(), just_talk_voice_profile_dir()]:
            base_resolved = base.resolve()
            candidate = (base / rel_path).resolve()
            if candidate.is_relative_to(base_resolved) and candidate.exists() and candidate.is_file():
                return candidate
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

    cleaned_takes: Dict[str, np.ndarray] = {}
    embeddings: List[np.ndarray] = []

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

    # Write clips only after all takes pass quality and consistency checks
    clips_dir.mkdir(parents=True, exist_ok=True)
    saved_clips: Dict[str, str] = {}
    for pid, clean in cleaned_takes.items():
        clip_path = clips_dir / f"{pid}.wav"
        write_take_wav(clip_path, clean, sr=SAMPLE_RATE)
        saved_clips[pid] = str(clip_path.relative_to(base))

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


def _slugify(name: str) -> str:
    import re

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "speaker"


def _voiceprint_stem(name: str) -> str:
    import hashlib

    digest = hashlib.sha1((name or "").encode("utf-8")).hexdigest()[:6]
    return f"{_slugify(name)}_{digest}"


@dataclass
class TeamVoiceprint:
    """Enrolled team member voiceprint (~15 s speech -> 512-d CAM++ embedding)."""

    name: str
    embedding: List[float] = field(default_factory=list)
    threshold: float = 0.62
    updated: str = ""
    duration_sec: float = 0.0
    source: str = "enrolled"  # enrolled | quick_enroll | corrected

    @property
    def embedding_array(self) -> Optional[np.ndarray]:
        if not self.embedding:
            return None
        arr = np.array(self.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return (arr / norm) if norm > 1e-6 else arr


def list_team_voiceprints(base_dir: Optional[Path] = None) -> List[TeamVoiceprint]:
    """List all enrolled team voiceprints saved in voice_profiles/."""
    base = base_dir or team_voiceprints_dir()
    if not base.exists():
        return []
    out: List[TeamVoiceprint] = []
    for p in sorted(base.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("name") and isinstance(d.get("embedding"), list):
                out.append(
                    TeamVoiceprint(
                        name=str(d["name"]),
                        embedding=d["embedding"],
                        threshold=float(d.get("threshold", 0.62)),
                        updated=str(d.get("updated", "")),
                        duration_sec=float(d.get("duration_sec", 0.0)),
                        source=str(d.get("source", "enrolled")),
                    )
                )
        except Exception:
            continue
    return out


def load_team_voiceprints(base_dir: Optional[Path] = None, include_primary: bool = True) -> Dict[str, np.ndarray]:
    """Return {speaker_name: normalized_512d_embedding} for all enrolled team members."""
    profiles: Dict[str, np.ndarray] = {}
    if include_primary and base_dir is None:
        primary = VoiceProfile.load()
        if primary is not None and primary.embedding_array is not None:
            profiles[primary.name or "Me"] = primary.embedding_array
    for tv in list_team_voiceprints(base_dir):
        arr = tv.embedding_array
        if arr is not None:
            profiles[tv.name] = arr
    return profiles


def save_team_voiceprint(
    name: str,
    audio_or_emb: np.ndarray,
    recognizer: Optional[SpeakerRecognizer] = None,
    threshold: float = 0.62,
    base_dir: Optional[Path] = None,
    source: str = "enrolled",
    is_embedding: Optional[bool] = None,
) -> Tuple[Optional[TeamVoiceprint], str]:
    """Enroll a teammate from ~15s audio (or a pre-computed 512-d embedding) and persist to voice_profiles/."""
    clean_name = (name or "").strip()
    if not clean_name:
        return None, "Please enter a name for this speaker."

    raw_arr = np.asarray(audio_or_emb, dtype=np.float32)
    duration_sec = 0.0
    if is_embedding is None:
        is_emb = raw_arr.ndim == 1 and (
            len(raw_arr) == SpeakerRecognizer.EMBEDDING_DIM
            or (len(raw_arr) in (8, 16) and recognizer is None)
        )
    else:
        is_emb = bool(is_embedding)

    if is_emb:
        arr = raw_arr.ravel()
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-6 or len(arr) < 4:
            return None, "Voiceprint embedding is empty."
        final_emb = (arr / norm).astype(np.float32)
    else:
        arr = raw_arr.ravel()
        if recognizer is None:
            recognizer = SpeakerRecognizer()
        cleaned = clean_take_audio(arr, sr=SAMPLE_RATE)
        duration_sec = round(len(cleaned) / SAMPLE_RATE, 2)
        if duration_sec < MIN_AUDIO_SECONDS:
            return None, f"Recording is too short ({duration_sec:.1f}s). Speak for at least {MIN_AUDIO_SECONDS:.1f}s (15s recommended)."
        # Extract embeddings across ~5s sub-windows for stability over a ~15s sample
        win = SAMPLE_RATE * 5
        embs = []
        if len(cleaned) >= win:
            for start in range(0, len(cleaned) - SAMPLE_RATE + 1, win):
                seg = cleaned[start : start + win]
                if len(seg) >= SAMPLE_RATE:
                    e = recognizer.extract_embedding(seg)
                    if e is not None:
                        embs.append(e)
        if not embs:
            e = recognizer.extract_embedding(cleaned)
            if e is not None:
                embs.append(e)
        if not embs:
            return None, "Could not extract CAM++ voice features from the audio."
        mean_emb = np.mean(embs, axis=0)
        norm = float(np.linalg.norm(mean_emb))
        final_emb = (mean_emb / norm).astype(np.float32) if norm > 1e-6 else embs[0]

    tv = TeamVoiceprint(
        name=clean_name,
        embedding=final_emb.tolist(),
        threshold=threshold,
        updated=datetime.now().isoformat(timespec="seconds"),
        duration_sec=duration_sec,
        source=source,
    )
    base = base_dir or team_voiceprints_dir()
    base.mkdir(parents=True, exist_ok=True)
    target: Optional[Path] = None
    for existing in sorted(base.glob("*.json")):
        try:
            if json.loads(existing.read_text(encoding="utf-8")).get("name") == clean_name:
                target = existing
                break
        except Exception:
            continue
    if target is None:
        target = base / f"{_voiceprint_stem(clean_name)}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(tv), indent=2), encoding="utf-8")
    tmp.replace(target)
    return tv, ""


def delete_team_voiceprint(name: str, base_dir: Optional[Path] = None) -> bool:
    base = base_dir or team_voiceprints_dir()
    if not base.exists():
        return False
    removed = False
    stems = {_voiceprint_stem(name), _slugify(name)}
    for p in list(base.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            if p.stem in stems:
                p.unlink(missing_ok=True)
                removed = True
            continue
        if d.get("name") == name:
            p.unlink(missing_ok=True)
            removed = True
    return removed


def match_voiceprint(
    emb: Optional[np.ndarray],
    voiceprints: Dict[str, np.ndarray],
    threshold: float = 0.62,
    min_margin: float = 0.04,
) -> Tuple[Optional[str], float]:
    """Match an embedding against enrolled voiceprints. Returns (None, score) if not confident—never guesses."""
    if emb is None or not voiceprints:
        return None, 0.0
    norm = float(np.linalg.norm(emb))
    if norm <= 1e-6:
        return None, 0.0
    unit = emb / norm

    scores: List[Tuple[str, float]] = []
    for name, ref in voiceprints.items():
        if ref is None or len(ref) != len(unit):
            continue
        rn = float(np.linalg.norm(ref))
        if rn <= 1e-6:
            continue
        sim = float(np.dot(unit, ref / rn))
        scores.append((name, sim))
    if not scores:
        return None, 0.0

    scores.sort(key=lambda x: x[1], reverse=True)
    best_name, best_sim = scores[0]
    if best_sim < threshold:
        return None, round(max(0.0, best_sim), 3)
    if len(scores) > 1 and (best_sim - scores[1][1]) < min_margin and scores[1][1] >= threshold * 0.9:
        return None, round(max(0.0, best_sim), 3)
    return best_name, round(best_sim, 3)


def extract_speaker_embedding_from_note(
    audio_path: Path,
    transcript: List[dict],
    speaker_key: str,
    recognizer: Optional[SpeakerRecognizer] = None,
) -> Optional[np.ndarray]:
    """Extract an averaged 512-d CAM++ embedding from all segments of `speaker_key` in a saved WAV."""
    audio = read_take_wav(Path(audio_path))
    if audio is None or len(audio) == 0:
        return None
    if recognizer is None:
        recognizer = SpeakerRecognizer()
    embs = []
    for turn in transcript or []:
        if turn.get("speaker") != speaker_key:
            continue
        s = max(0, int(float(turn.get("start", 0.0)) * SAMPLE_RATE))
        e = min(len(audio), int(float(turn.get("end", 0.0)) * SAMPLE_RATE))
        if e - s < int(SAMPLE_RATE * 0.8):
            continue
        emb = recognizer.extract_embedding(audio[s:e])
        if emb is not None:
            embs.append(emb)
    if not embs:
        return None
    mean_emb = np.mean(embs, axis=0)
    norm = float(np.linalg.norm(mean_emb))
    return (mean_emb / norm).astype(np.float32) if norm > 1e-6 else embs[0]

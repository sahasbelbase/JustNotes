"""Offline VAD, CAM++ speaker change detection, clustering, and overlap detection.

Works identically on macOS, Windows, and Linux using NumPy + ONNX Runtime (CAM++).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .voice_profile import match_voiceprint

SAMPLE_RATE = 16000
OVERLAPPING_LABEL = "Overlapping speech"


@dataclass
class DiarizedSegment:
    start: float  # seconds
    end: float
    speaker: str  # enrolled name, "U1"/"S1", or OVERLAPPING_LABEL
    confidence: float = 0.0
    overlapping: bool = False


def vad_speech_spans(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    frame_ms: int = 30,
    min_speech_sec: float = 0.25,
    merge_gap_sec: float = 0.35,
    pad_sec: float = 0.10,
) -> List[Tuple[int, int]]:
    """Return [(start_sample, end_sample)] of voiced speech using adaptive energy thresholding."""
    if audio is None or len(audio) == 0:
        return []
    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return [(0, len(audio))] if float(np.max(np.abs(audio))) >= 0.002 else []

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)

    # Estimate ambient noise floor from quietest 5th percentile of frames; never let a loud speaker
    # push the threshold so high that quieter speakers across the table get dropped.
    noise_floor = float(np.percentile(rms, 5))
    peak_rms = float(np.max(rms))
    if peak_rms < 0.0015:
        return []

    thresh = max(0.003, min(0.015, noise_floor * 2.5))
    active = rms >= thresh

    # Smooth isolated single-frame dips/spikes
    raw_spans: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for idx, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            seg_start = idx
        elif not flag and in_seg:
            in_seg = False
            raw_spans.append((seg_start * frame_len, idx * frame_len))
    if in_seg:
        raw_spans.append((seg_start * frame_len, len(audio)))

    if not raw_spans:
        return []

    # Merge spans separated by short gaps (word/breath pauses)
    merge_gap = int(merge_gap_sec * sr)
    merged: List[Tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        ps, pe = merged[-1]
        if s - pe <= merge_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    min_samples = int(min_speech_sec * sr)
    pad = int(pad_sec * sr)
    out: List[Tuple[int, int]] = []
    for s, e in merged:
        if e - s >= min_samples:
            out.append((max(0, s - pad), min(len(audio), e + pad)))

    # Re-merge after padding if overlapping
    final: List[Tuple[int, int]] = []
    for s, e in out:
        if final and s <= final[-1][1]:
            final[-1] = (final[-1][0], max(final[-1][1], e))
        else:
            final.append((s, e))
    return final


def detect_speaker_changes(
    audio: np.ndarray,
    recognizer,
    sr: int = SAMPLE_RATE,
    win_sec: float = 1.5,
    hop_sec: float = 0.5,
    min_seg_sec: float = 1.2,
    change_threshold: float = 0.55,
) -> List[Tuple[int, int]]:
    """Split continuous speech at speaker-change boundaries using sliding-window CAM++ cosine similarity."""
    if recognizer is None or len(audio) < int((min_seg_sec * 2) * sr):
        return [(0, len(audio))]

    win = int(win_sec * sr)
    hop = int(hop_sec * sr)
    if len(audio) <= win + hop:
        return [(0, len(audio))]

    centers: List[int] = []
    embs: List[np.ndarray] = []
    for start in range(0, len(audio) - win + 1, hop):
        seg = audio[start : start + win]
        if float(np.max(np.abs(seg))) < 0.002:
            continue
        emb = recognizer.extract_embedding(seg)
        if emb is not None:
            norm = float(np.linalg.norm(emb))
            if norm > 1e-6:
                centers.append(start + win // 2)
                embs.append(emb / norm)

    if len(embs) < 2:
        return [(0, len(audio))]

    sims = [float(np.dot(embs[i], embs[i + 1])) for i in range(len(embs) - 1)]
    min_seg = int(min_seg_sec * sr)

    cuts = [0]
    for i, sim in enumerate(sims):
        if sim >= change_threshold:
            continue
        # Only pick local minima in similarity
        left_ok = i == 0 or sim <= sims[i - 1]
        right_ok = i == len(sims) - 1 or sim <= sims[i + 1]
        if not (left_ok and right_ok):
            continue
        cut_pos = (centers[i] + centers[i + 1]) // 2
        if cut_pos - cuts[-1] >= min_seg and len(audio) - cut_pos >= min_seg:
            cuts.append(cut_pos)
    cuts.append(len(audio))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def is_overlapping_speech(
    segment: np.ndarray,
    recognizer,
    enrolled_profiles: Optional[Dict[str, np.ndarray]] = None,
    centroids: Optional[List[np.ndarray]] = None,
    sr: int = SAMPLE_RATE,
    sub_win_sec: float = 0.8,
    sub_hop_sec: float = 0.4,
    overlap_sim: float = 0.50,
    close_margin: float = 0.07,
    seg_emb: Optional[np.ndarray] = None,
) -> bool:
    """Detect whether two speakers are talking simultaneously within `segment`."""
    if recognizer is None or len(segment) < int(1.0 * sr):
        return False

    references: List[Tuple[str, np.ndarray]] = []
    for name, emb in (enrolled_profiles or {}).items():
        if emb is not None and np.linalg.norm(emb) > 1e-6:
            references.append((name, emb / np.linalg.norm(emb)))
    for idx, c in enumerate(centroids or []):
        if c is not None and np.linalg.norm(c) > 1e-6:
            references.append((f"__c{idx}", c / np.linalg.norm(c)))

    if len(references) < 2:
        return False

    # Check whole-segment similarity against known references for simultaneous double activation
    if seg_emb is None:
        seg_emb = recognizer.extract_embedding(segment)
    if seg_emb is not None:
        sn = float(np.linalg.norm(seg_emb))
        if sn > 1e-6:
            u = seg_emb / sn
            scores = sorted(((name, float(np.dot(u, ref))) for name, ref in references), key=lambda x: x[1], reverse=True)
            top1_name, top1 = scores[0]
            top2_name, top2 = scores[1]
            if top1_name != top2_name and top1 >= overlap_sim and top2 >= overlap_sim and (top1 - top2) <= close_margin:
                return True

    # Sub-window check: simultaneous blend in a sub-window OR rapid alternation (A -> B -> A)
    win = int(sub_win_sec * sr)
    hop = int(sub_hop_sec * sr)
    if len(segment) < win + hop:
        return False

    sub_winners: List[str] = []
    for start in range(0, len(segment) - win + 1, hop):
        sub = segment[start : start + win]
        if float(np.max(np.abs(sub))) < 0.002:
            continue
        e = recognizer.extract_embedding(sub)
        if e is None or np.linalg.norm(e) <= 1e-6:
            continue
        ue = e / np.linalg.norm(e)
        scores = sorted(((n, float(np.dot(ue, r))) for n, r in references), key=lambda x: x[1], reverse=True)
        if scores[0][1] >= overlap_sim and scores[1][1] >= overlap_sim and (scores[0][1] - scores[1][1]) <= close_margin:
            return True
        if scores[0][1] >= overlap_sim:
            sub_winners.append(scores[0][0])

    # Require alternation (a speaker re-appearing after another) rather than a one-way transition
    if len(sub_winners) >= 3 and len(segment) <= int(3.0 * sr):
        transitions = sum(1 for i in range(len(sub_winners) - 1) if sub_winners[i] != sub_winners[i + 1])
        if transitions >= 2:
            return True

    return False


def diarize_audio(
    audio: np.ndarray,
    recognizer,
    enrolled_profiles: Optional[Dict[str, np.ndarray]] = None,
    sr: int = SAMPLE_RATE,
    match_threshold: float = 0.62,
    cluster_threshold: float = 0.50,
) -> List[DiarizedSegment]:
    """Run full offline VAD + speaker change detection + overlap check + CAM++ clustering."""
    speech_spans = vad_speech_spans(audio, sr=sr)
    if not speech_spans:
        return []

    raw_pieces: List[Tuple[int, int]] = []
    for s, e in speech_spans:
        for cs, ce in detect_speaker_changes(audio[s:e], recognizer, sr=sr):
            raw_pieces.append((s + cs, s + ce))

    enrolled = dict(enrolled_profiles or {})
    centroids: List[np.ndarray] = []
    prefix = "U" if enrolled else "S"
    out: List[DiarizedSegment] = []

    for s, e in raw_pieces:
        seg = audio[s:e]
        start_s, end_s = round(s / sr, 3), round(e / sr, 3)
        if recognizer is None or len(seg) < int(0.4 * sr):
            speaker = out[-1].speaker if out else (f"{prefix}1")
            out.append(DiarizedSegment(start_s, end_s, speaker, 0.0, False))
            continue

        emb = recognizer.extract_embedding(seg)
        if is_overlapping_speech(seg, recognizer, enrolled_profiles=enrolled, centroids=centroids, sr=sr, seg_emb=emb):
            out.append(DiarizedSegment(start_s, end_s, OVERLAPPING_LABEL, 0.0, True))
            continue

        if emb is None:
            speaker = out[-1].speaker if out else (f"{prefix}1")
            out.append(DiarizedSegment(start_s, end_s, speaker, 0.0, False))
            continue

        if enrolled:
            matched, sim = match_voiceprint(emb, enrolled, threshold=match_threshold)
            if matched:
                out.append(DiarizedSegment(start_s, end_s, matched, sim, False))
                continue

        sims = [float(np.dot(emb, c / np.linalg.norm(c))) for c in centroids]
        if sims and max(sims) >= cluster_threshold:
            idx = int(np.argmax(sims))
            centroids[idx] = centroids[idx] + emb
            conf = round(max(sims), 3)
        else:
            centroids.append(emb.copy())
            idx = len(centroids) - 1
            conf = 1.0
        out.append(DiarizedSegment(start_s, end_s, f"{prefix}{idx + 1}", conf, False))

    # Merge consecutive segments with identical speaker separated by < 0.5s
    merged: List[DiarizedSegment] = []
    for seg in out:
        if merged and merged[-1].speaker == seg.speaker and seg.start - merged[-1].end <= 0.5 and not seg.overlapping:
            merged[-1].end = seg.end
        else:
            merged.append(seg)
    return merged

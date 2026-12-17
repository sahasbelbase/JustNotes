#!/usr/bin/env python3
"""Evaluate Just Notes offline speaker diarization against ground-truth JSON or RTTM.

Usage:
  uv run python scripts/test_diarization.py meeting.wav ground_truth.json
  uv run python scripts/test_diarization.py meeting.wav labels.rttm --enroll Alice=alice.wav --enroll Bob=bob.wav
  uv run python scripts/test_diarization.py meeting.wav ground_truth.json --voiceprints-dir ./voice_profiles
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from just_notes.audio.diarize import (
    OVERLAPPING_LABEL,
    SAMPLE_RATE,
    DiarizedSegment,
    diarize_audio,
    vad_speech_spans,
)
from just_notes.audio.speaker_recognizer import SpeakerRecognizer
from just_notes.audio.voice_profile import load_team_voiceprints

_CLUSTER_LABEL_RE = re.compile(r"^[SU]\d+$")
_EPS = 1e-9


@dataclass
class GroundTruthSegment:
    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SegmentComparison:
    index: int
    start: float
    end: float
    ground_truth: str
    predicted_summary: str
    matched: bool
    correct_sec: float
    overlap_sec: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SpeakerMetrics:
    speaker: str
    total_sec: float = 0.0
    correct_sec: float = 0.0
    total_segments: int = 0
    correct_segments: int = 0

    @property
    def time_accuracy(self) -> float:
        return (self.correct_sec / self.total_sec) if self.total_sec > _EPS else 0.0

    @property
    def segment_accuracy(self) -> float:
        return (self.correct_segments / self.total_segments) if self.total_segments > 0 else 0.0


@dataclass
class DiarizationEvaluation:
    predicted: List[DiarizedSegment]
    ground_truth: List[GroundTruthSegment]
    cluster_mapping: Dict[str, str]
    comparisons: List[SegmentComparison]
    per_speaker: Dict[str, SpeakerMetrics]
    total_gt_sec: float
    correct_gt_sec: float
    missed_speech_sec: float
    false_alarm_sec: float
    total_segments: int
    correct_segments: int
    predicted_overlap_count: int
    ground_truth_overlap_count: int
    overlap_intervals_sec: float = 0.0
    correct_overlap_sec: float = 0.0
    enrolled_names: List[str] = field(default_factory=list)

    @property
    def time_weighted_accuracy(self) -> float:
        return (self.correct_gt_sec / self.total_gt_sec) if self.total_gt_sec > _EPS else 0.0

    @property
    def segment_accuracy(self) -> float:
        return (self.correct_segments / self.total_segments) if self.total_segments > 0 else 0.0


def load_wav_16k_mono(path: Path) -> np.ndarray:
    """Read a PCM WAV file as mono 16kHz float32 in [-1.0, 1.0]."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"WAV file not found: {p}")
    with wave.open(str(p), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        frames = w.readframes(w.getnframes())

    if sw == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw * 8}-bit in {p}")

    if ch > 1 and len(audio) > 0:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE and len(audio) > 0:
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, max(1, int(round(len(audio) * SAMPLE_RATE / sr))), endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio.astype(np.float32)


def _parse_json_ground_truth(text: str, source: Path) -> List[GroundTruthSegment]:
    data = json.loads(text)
    if isinstance(data, dict):
        items = data.get("segments") if isinstance(data.get("segments"), list) else data.get("turns")
    elif isinstance(data, list):
        items = data
    else:
        items = None

    if not isinstance(items, list):
        raise ValueError(f"Ground-truth JSON must be a list of {{speaker, start, end}}: {source}")

    out: List[GroundTruthSegment] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid ground-truth entry at index {idx} in {source}")
        if "speaker" not in item or "start" not in item or "end" not in item:
            raise ValueError(f"Missing speaker/start/end at index {idx} in {source}")
        speaker = str(item["speaker"]).strip()
        start = float(item["start"])
        end = float(item["end"])
        if not speaker:
            raise ValueError(f"Empty speaker at index {idx} in {source}")
        if end < start:
            raise ValueError(f"Ground-truth end < start ({end} < {start}) at index {idx} in {source}")
        out.append(GroundTruthSegment(speaker=speaker, start=start, end=end))
    return sorted(out, key=lambda s: (s.start, s.end, s.speaker))


def _parse_rttm_ground_truth(text: str, source: Path) -> List[GroundTruthSegment]:
    out: List[GroundTruthSegment] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        parts = line.split()
        if parts[0].upper() != "SPEAKER":
            continue
        if len(parts) < 8:
            raise ValueError(f"Invalid RTTM SPEAKER line {line_no} in {source}: expected >= 8 fields")
        start = float(parts[3])
        dur = float(parts[4])
        if dur < 0:
            raise ValueError(f"Negative RTTM duration at line {line_no} in {source}")
        speaker = parts[7].strip()
        if not speaker or speaker == "<NA>":
            speaker = parts[1].strip() or "unknown"
        out.append(GroundTruthSegment(speaker=speaker, start=start, end=start + dur))
    return sorted(out, key=lambda s: (s.start, s.end, s.speaker))


def load_ground_truth(path: Path) -> List[GroundTruthSegment]:
    """Load ground-truth segments from a JSON file or an RTTM file."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {p}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix == ".rttm":
        return _parse_rttm_ground_truth(text, p)
    if suffix == ".json":
        return _parse_json_ground_truth(text, p)
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        return _parse_json_ground_truth(text, p)
    return _parse_rttm_ground_truth(text, p)


def parse_enroll_spec(spec: str) -> Tuple[str, Path]:
    """Parse `--enroll Name=wav_path` into (Name, Path)."""
    if "=" not in spec:
        raise ValueError(f"Invalid --enroll argument {spec!r}; expected Name=wav_path")
    name, raw_path = spec.split("=", 1)
    clean_name = name.strip()
    if not clean_name:
        raise ValueError(f"Empty speaker name in --enroll argument {spec!r}")
    wav_path = Path(raw_path.strip()).expanduser()
    if not raw_path.strip():
        raise ValueError(f"Empty WAV path in --enroll argument {spec!r}")
    return clean_name, wav_path


def extract_enrollment_embedding(wav_path: Path, recognizer) -> np.ndarray:
    """Extract an L2-normalized voiceprint embedding from an enrollment WAV file."""
    audio = load_wav_16k_mono(wav_path)
    if len(audio) == 0:
        raise ValueError(f"Enrollment WAV is empty: {wav_path}")

    spans = vad_speech_spans(audio, sr=SAMPLE_RATE)
    if not spans:
        spans = [(0, len(audio))]

    embs: List[np.ndarray] = []
    win = SAMPLE_RATE * 5
    for s, e in spans:
        clip = audio[s:e]
        if len(clip) >= win:
            for start in range(0, len(clip) - SAMPLE_RATE + 1, win):
                sub = clip[start : start + win]
                if len(sub) >= SAMPLE_RATE:
                    emb = recognizer.extract_embedding(sub)
                    if emb is not None and np.linalg.norm(emb) > 1e-6:
                        embs.append(emb)
        else:
            emb = recognizer.extract_embedding(clip)
            if emb is not None and np.linalg.norm(emb) > 1e-6:
                embs.append(emb)

    if not embs:
        emb = recognizer.extract_embedding(audio)
        if emb is not None and np.linalg.norm(emb) > 1e-6:
            embs.append(emb)

    if not embs:
        raise ValueError(f"Could not extract speaker embedding from enrollment WAV: {wav_path}")

    mean_emb = np.mean(embs, axis=0)
    norm = float(np.linalg.norm(mean_emb))
    if norm <= 1e-6:
        raise ValueError(f"Zero-norm speaker embedding extracted from: {wav_path}")
    return (mean_emb / norm).astype(np.float32)


def build_enrolled_profiles(
    enroll_specs: Sequence[str] = (),
    voiceprints_dir: Optional[Path] = None,
    recognizer=None,
    use_default_voiceprints: bool = False,
) -> Dict[str, np.ndarray]:
    """Load enrolled voiceprints from a directory and/or --enroll Name=wav_path flags."""
    profiles: Dict[str, np.ndarray] = {}
    if voiceprints_dir is not None:
        vp_dir = Path(voiceprints_dir).expanduser()
        if not vp_dir.exists():
            raise FileNotFoundError(f"Voiceprints directory not found: {vp_dir}")
        profiles.update(load_team_voiceprints(base_dir=vp_dir, include_primary=False))
    elif use_default_voiceprints:
        profiles.update(load_team_voiceprints(include_primary=True))

    if enroll_specs:
        if recognizer is None:
            raise ValueError("Recognizer is required to enroll speakers from WAV files")
        for spec in enroll_specs:
            name, wav_path = parse_enroll_spec(spec)
            profiles[name] = extract_enrollment_embedding(wav_path, recognizer)

    return profiles


def _is_cluster_label(label: str) -> bool:
    return bool(_CLUSTER_LABEL_RE.match(label))


def _compute_cluster_mapping(
    predicted: Sequence[DiarizedSegment],
    ground_truth: Sequence[GroundTruthSegment],
    enrolled_names: Set[str],
) -> Dict[str, str]:
    """Find optimal 1-to-1 mapping from anonymous cluster labels (S1/U1/...) to un-enrolled GT speakers."""
    gt_speakers = sorted({g.speaker for g in ground_truth if g.speaker != OVERLAPPING_LABEL})
    pred_labels = sorted({p.speaker for p in predicted if p.speaker != OVERLAPPING_LABEL and not p.overlapping})

    fixed_pred = {p for p in pred_labels if not _is_cluster_label(p) or p in gt_speakers}
    fixed_gt = set(enrolled_names) | (fixed_pred & set(gt_speakers))

    unmapped_clusters = [p for p in pred_labels if p not in fixed_pred]
    unmapped_gt = [g for g in gt_speakers if g not in fixed_gt]

    if not unmapped_clusters or not unmapped_gt:
        return {}

    overlap_matrix: Dict[Tuple[str, str], float] = {}
    for p in predicted:
        if p.speaker not in unmapped_clusters:
            continue
        for g in ground_truth:
            if g.speaker not in unmapped_gt:
                continue
            ov = min(p.end, g.end) - max(p.start, g.start)
            if ov > _EPS:
                key = (p.speaker, g.speaker)
                overlap_matrix[key] = overlap_matrix.get(key, 0.0) + ov

    best_score = -1.0
    best_map: Dict[str, str] = {}

    if len(unmapped_clusters) <= 8 and len(unmapped_gt) <= 8:
        k = min(len(unmapped_clusters), len(unmapped_gt))
        if len(unmapped_clusters) <= len(unmapped_gt):
            for perm in itertools.permutations(unmapped_gt, k):
                score = sum(overlap_matrix.get((c, g), 0.0) for c, g in zip(unmapped_clusters, perm))
                if score > best_score:
                    best_score = score
                    best_map = {
                        c: g
                        for c, g in zip(unmapped_clusters, perm)
                        if overlap_matrix.get((c, g), 0.0) > _EPS
                    }
        else:
            for perm in itertools.permutations(unmapped_clusters, k):
                score = sum(overlap_matrix.get((c, g), 0.0) for c, g in zip(perm, unmapped_gt))
                if score > best_score:
                    best_score = score
                    best_map = {
                        c: g
                        for c, g in zip(perm, unmapped_gt)
                        if overlap_matrix.get((c, g), 0.0) > _EPS
                    }
    else:
        used_c: Set[str] = set()
        used_g: Set[str] = set()
        for (c, g), val in sorted(overlap_matrix.items(), key=lambda kv: kv[1], reverse=True):
            if val > _EPS and c not in used_c and g not in used_g:
                best_map[c] = g
                used_c.add(c)
                used_g.add(g)

    return best_map


def _map_pred_speaker(seg: DiarizedSegment, cluster_mapping: Dict[str, str]) -> str:
    if seg.overlapping or seg.speaker == OVERLAPPING_LABEL:
        return OVERLAPPING_LABEL
    return cluster_mapping.get(seg.speaker, seg.speaker)


def _count_contiguous_true(intervals: Sequence[Tuple[float, float, bool]]) -> int:
    count = 0
    in_run = False
    last_end: Optional[float] = None
    for s, e, flag in intervals:
        if not flag:
            in_run = False
            last_end = None
            continue
        if not in_run or (last_end is not None and s - last_end > 1e-4):
            count += 1
        in_run = True
        last_end = e
    return count


def evaluate_diarization(
    predicted: Sequence[DiarizedSegment],
    ground_truth: Sequence[GroundTruthSegment],
    enrolled_names: Iterable[str] = (),
) -> DiarizationEvaluation:
    """Compare predicted DiarizedSegments against GroundTruthSegments."""
    enrolled_set = {str(n) for n in enrolled_names}
    gt_list = sorted(ground_truth, key=lambda s: (s.start, s.end, s.speaker))
    pred_list = sorted(predicted, key=lambda s: (s.start, s.end, s.speaker))

    cluster_mapping = _compute_cluster_mapping(pred_list, gt_list, enrolled_set)

    # Elementary timeline boundaries across all GT and predicted segments
    points: Set[float] = set()
    for g in gt_list:
        points.add(g.start)
        points.add(g.end)
    for p in pred_list:
        points.add(p.start)
        points.add(p.end)
    sorted_pts = sorted(points)

    per_speaker: Dict[str, SpeakerMetrics] = {}
    for g in gt_list:
        if g.speaker not in per_speaker:
            per_speaker[g.speaker] = SpeakerMetrics(speaker=g.speaker)

    total_gt_sec = 0.0
    correct_gt_sec = 0.0
    missed_speech_sec = 0.0
    false_alarm_sec = 0.0
    overlap_intervals_sec = 0.0
    correct_overlap_sec = 0.0
    gt_overlap_flags: List[Tuple[float, float, bool]] = []

    for i in range(len(sorted_pts) - 1):
        t0, t1 = sorted_pts[i], sorted_pts[i + 1]
        dt = t1 - t0
        if dt <= _EPS:
            continue

        active_gt = [g.speaker for g in gt_list if g.start < t1 - _EPS and g.end > t0 + _EPS]
        active_pred = [_map_pred_speaker(p, cluster_mapping) for p in pred_list if p.start < t1 - _EPS and p.end > t0 + _EPS]

        gt_unique = set(active_gt)
        pred_unique = set(active_pred)

        is_gt_overlap = len(gt_unique) > 1 or OVERLAPPING_LABEL in gt_unique
        gt_overlap_flags.append((t0, t1, is_gt_overlap))

        if not gt_unique:
            if pred_unique:
                false_alarm_sec += dt
            continue

        total_gt_sec += dt
        if not pred_unique:
            missed_speech_sec += dt

        if is_gt_overlap:
            overlap_intervals_sec += dt
            if OVERLAPPING_LABEL in pred_unique:
                correct_gt_sec += dt
                correct_overlap_sec += dt
            for spk in gt_unique:
                m = per_speaker[spk]
                m.total_sec += dt
                if OVERLAPPING_LABEL in pred_unique or spk in pred_unique:
                    m.correct_sec += dt
        else:
            spk = next(iter(gt_unique))
            m = per_speaker[spk]
            m.total_sec += dt
            if pred_unique == {spk}:
                correct_gt_sec += dt
                m.correct_sec += dt

    # Segment-by-segment comparison for every ground-truth segment
    comparisons: List[SegmentComparison] = []
    correct_segments = 0

    for idx, g in enumerate(gt_list, start=1):
        per_speaker[g.speaker].total_segments += 1
        dur = g.duration

        # Sub-intervals within [g.start, g.end] to measure overlap & correctness accurately
        sub_pts = sorted(
            {g.start, g.end}
            | {min(g.end, max(g.start, og.start)) for og in gt_list}
            | {min(g.end, max(g.start, og.end)) for og in gt_list}
            | {min(g.end, max(g.start, p.start)) for p in pred_list}
            | {min(g.end, max(g.start, p.end)) for p in pred_list}
        )

        pred_dur_by_label: Dict[str, float] = {}
        correct_sec = 0.0
        total_pred_overlap_sec = 0.0

        for j in range(len(sub_pts) - 1):
            t0, t1 = sub_pts[j], sub_pts[j + 1]
            dt = t1 - t0
            if dt <= _EPS:
                continue
            gt_here = {og.speaker for og in gt_list if og.start < t1 - _EPS and og.end > t0 + _EPS}
            pred_here = [p for p in pred_list if p.start < t1 - _EPS and p.end > t0 + _EPS]
            if pred_here:
                total_pred_overlap_sec += dt
            for p in pred_here:
                raw = OVERLAPPING_LABEL if (p.overlapping or p.speaker == OVERLAPPING_LABEL) else p.speaker
                mapped = cluster_mapping.get(raw, raw) if raw != OVERLAPPING_LABEL else OVERLAPPING_LABEL
                disp = f"{raw}->{mapped}" if (raw != mapped and raw != OVERLAPPING_LABEL) else raw
                pred_dur_by_label[disp] = pred_dur_by_label.get(disp, 0.0) + dt

            pred_mapped_here = {_map_pred_speaker(p, cluster_mapping) for p in pred_here}
            if len(gt_here) > 1 or g.speaker == OVERLAPPING_LABEL:
                if OVERLAPPING_LABEL in pred_mapped_here or g.speaker in pred_mapped_here:
                    correct_sec += dt
            else:
                if pred_mapped_here == {g.speaker}:
                    correct_sec += dt

        matched = (dur <= _EPS and total_pred_overlap_sec >= 0.0) or (
            correct_sec > _EPS and (correct_sec / dur) >= 0.5 - 1e-6
        )
        if matched:
            correct_segments += 1
            per_speaker[g.speaker].correct_segments += 1

        if pred_dur_by_label:
            pred_summary = ", ".join(
                f"{lbl} ({d:.2f}s)" for lbl, d in sorted(pred_dur_by_label.items(), key=lambda kv: kv[1], reverse=True)
            )
        else:
            pred_summary = "(none)"

        comparisons.append(
            SegmentComparison(
                index=idx,
                start=g.start,
                end=g.end,
                ground_truth=g.speaker,
                predicted_summary=pred_summary,
                matched=matched,
                correct_sec=round(correct_sec, 3),
                overlap_sec=round(total_pred_overlap_sec, 3),
            )
        )

    pred_overlap_count = sum(1 for p in pred_list if p.overlapping or p.speaker == OVERLAPPING_LABEL)
    gt_overlap_count = _count_contiguous_true(gt_overlap_flags)

    return DiarizationEvaluation(
        predicted=pred_list,
        ground_truth=gt_list,
        cluster_mapping=cluster_mapping,
        comparisons=comparisons,
        per_speaker=per_speaker,
        total_gt_sec=round(total_gt_sec, 3),
        correct_gt_sec=round(correct_gt_sec, 3),
        missed_speech_sec=round(missed_speech_sec, 3),
        false_alarm_sec=round(false_alarm_sec, 3),
        total_segments=len(gt_list),
        correct_segments=correct_segments,
        predicted_overlap_count=pred_overlap_count,
        ground_truth_overlap_count=gt_overlap_count,
        overlap_intervals_sec=round(overlap_intervals_sec, 3),
        correct_overlap_sec=round(correct_overlap_sec, 3),
        enrolled_names=sorted(enrolled_set),
    )


def format_report(
    evaluation: DiarizationEvaluation,
    wav_path: Optional[Path] = None,
    gt_path: Optional[Path] = None,
) -> str:
    """Format a human-readable evaluation report."""
    lines: List[str] = ["=== DIARIZATION EVALUATION ==="]
    if wav_path is not None:
        lines.append(f"Audio:        {wav_path}")
    if gt_path is not None:
        lines.append(f"Ground truth: {gt_path}")
    lines.append(
        f"Enrolled:     {', '.join(evaluation.enrolled_names) if evaluation.enrolled_names else '(none - unsupervised clustering)'}"
    )
    if evaluation.cluster_mapping:
        mapping_str = ", ".join(f"{k} -> {v}" for k, v in sorted(evaluation.cluster_mapping.items()))
        lines.append(f"Cluster map:  {mapping_str}")

    lines.extend(["", "=== PREDICTED SEGMENTS ==="])
    if not evaluation.predicted:
        lines.append("(no speech detected)")
    else:
        for idx, seg in enumerate(evaluation.predicted, start=1):
            ov_tag = " [OVERLAP]" if (seg.overlapping or seg.speaker == OVERLAPPING_LABEL) else ""
            lines.append(
                f"{idx:>2}. [{seg.start:6.2f}s - {seg.end:6.2f}s] ({seg.end - seg.start:5.2f}s) "
                f"{seg.speaker:<18} conf={seg.confidence:.3f}{ov_tag}"
            )

    lines.extend(["", "=== SEGMENT-BY-SEGMENT (GROUND TRUTH vs PREDICTED) ==="])
    if not evaluation.comparisons:
        lines.append("(no ground-truth segments)")
    else:
        lines.append(f"{'#':>3}  {'Time':<17}  {'Dur':>6}  {'Ground Truth':<16}  {'Predicted':<28}  {'Status'}")
        for c in evaluation.comparisons:
            status = "PASS" if c.matched else "MISS"
            time_range = f"{c.start:6.2f}s-{c.end:6.2f}s"
            lines.append(
                f"{c.index:>3}  {time_range:<17}  {c.duration:5.2f}s  {c.ground_truth:<16}  "
                f"{c.predicted_summary:<28}  {status} ({c.correct_sec:.2f}s/{c.duration:.2f}s)"
            )

    lines.extend(["", "=== PER-SPEAKER ACCURACY ==="])
    if not evaluation.per_speaker:
        lines.append("(none)")
    else:
        for spk in sorted(evaluation.per_speaker):
            m = evaluation.per_speaker[spk]
            time_pct = f"{m.time_accuracy * 100:5.1f}%" if m.total_sec > _EPS else "  N/A"
            lines.append(
                f"- {spk:<18} time={time_pct} ({m.correct_sec:.2f}s/{m.total_sec:.2f}s)  "
                f"segments={m.segment_accuracy * 100:5.1f}% ({m.correct_segments}/{m.total_segments})"
            )

    lines.extend(["", "=== SUMMARY ==="])
    lines.append(
        f"Time-weighted accuracy: {evaluation.time_weighted_accuracy * 100:5.1f}% "
        f"({evaluation.correct_gt_sec:.2f}s / {evaluation.total_gt_sec:.2f}s)"
    )
    lines.append(
        f"Segment accuracy:       {evaluation.segment_accuracy * 100:5.1f}% "
        f"({evaluation.correct_segments} / {evaluation.total_segments})"
    )
    lines.append(
        f"Overlap count:          predicted={evaluation.predicted_overlap_count}, "
        f"ground_truth={evaluation.ground_truth_overlap_count}"
    )
    if evaluation.missed_speech_sec > _EPS or evaluation.false_alarm_sec > _EPS:
        lines.append(
            f"Timing gaps:            missed={evaluation.missed_speech_sec:.2f}s, "
            f"false_alarm={evaluation.false_alarm_sec:.2f}s"
        )
    return "\n".join(lines) + "\n"


def run_diarization_eval(
    wav_path: Path,
    ground_truth_path: Path,
    enroll_specs: Sequence[str] = (),
    voiceprints_dir: Optional[Path] = None,
    use_default_voiceprints: bool = False,
    match_threshold: float = 0.62,
    cluster_threshold: float = 0.50,
    recognizer=None,
) -> Tuple[DiarizationEvaluation, str]:
    """Load WAV, ground truth, and optional voiceprints, run diarize_audio(), and format report."""
    audio = load_wav_16k_mono(wav_path)
    ground_truth = load_ground_truth(ground_truth_path)

    if recognizer is None:
        recognizer = SpeakerRecognizer()
        if not recognizer.is_available():
            raise RuntimeError(
                "CAM++ speaker recognizer model is unavailable. Run `uv run python scripts/download_models.py` first."
            )

    enrolled = build_enrolled_profiles(
        enroll_specs=enroll_specs,
        voiceprints_dir=voiceprints_dir,
        recognizer=recognizer,
        use_default_voiceprints=use_default_voiceprints,
    )

    predicted = diarize_audio(
        audio,
        recognizer,
        enrolled_profiles=enrolled or None,
        sr=SAMPLE_RATE,
        match_threshold=match_threshold,
        cluster_threshold=cluster_threshold,
    )
    evaluation = evaluate_diarization(predicted, ground_truth, enrolled_names=enrolled.keys())
    report = format_report(evaluation, wav_path=wav_path, gt_path=ground_truth_path)
    return evaluation, report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline speaker diarization on a WAV file and compare against JSON or RTTM ground truth."
    )
    parser.add_argument("wav_path", type=Path, help="Path to multi-speaker WAV file")
    parser.add_argument("ground_truth", type=Path, help="Path to ground-truth JSON or RTTM file")
    parser.add_argument(
        "--enroll",
        action="append",
        default=[],
        metavar="Name=wav_path",
        help="Enroll a speaker from a reference WAV file (repeatable)",
    )
    parser.add_argument(
        "--voiceprints-dir",
        type=Path,
        default=None,
        help="Directory containing enrolled team voiceprint JSON files",
    )
    parser.add_argument(
        "--use-default-voiceprints",
        action="store_true",
        help="Also load saved primary/team voiceprints from app data directory",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.62,
        help="Cosine similarity threshold for matching enrolled voiceprints (default: 0.62)",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.50,
        help="Cosine similarity threshold for clustering unknown speakers (default: 0.50)",
    )
    args = parser.parse_args(argv)

    try:
        _, report = run_diarization_eval(
            wav_path=args.wav_path,
            ground_truth_path=args.ground_truth,
            enroll_specs=args.enroll,
            voiceprints_dir=args.voiceprints_dir,
            use_default_voiceprints=args.use_default_voiceprints,
            match_threshold=args.match_threshold,
            cluster_threshold=args.cluster_threshold,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

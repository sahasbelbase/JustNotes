"""Unit tests for scripts/test_diarization.py CLI and evaluation metrics."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from just_notes.audio.diarize import OVERLAPPING_LABEL, SAMPLE_RATE, DiarizedSegment
from just_notes.audio.voice_profile import save_team_voiceprint, write_take_wav
from scripts.test_diarization import (
    GroundTruthSegment,
    evaluate_diarization,
    load_ground_truth,
    load_wav_16k_mono,
    main,
    parse_enroll_spec,
    run_diarization_eval,
)


def _tone(freq_hz: float, duration_sec: float, amp: float = 0.25, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _silence(duration_sec: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    return np.zeros(int(round(duration_sec * sr)), dtype=np.float32)


class _ToneStubRecognizer:
    """Stub CAM++ recognizer mapping 220/440/660 Hz tones (and blends) to orthogonal embeddings."""

    TARGET_FREQS = (220.0, 440.0, 660.0)

    def is_available(self) -> bool:
        return True

    def extract_embedding(self, audio: np.ndarray, sr: int = SAMPLE_RATE):
        if audio is None or len(audio) < 400:
            return None
        spec = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
        energies = []
        for target in self.TARGET_FREQS:
            mask = np.abs(freqs - target) <= 25.0
            energies.append(float(np.max(spec[mask])) if np.any(mask) else 0.0)

        peak = max(energies)
        if peak < 1e-3:
            return None

        emb = np.zeros(8, dtype=np.float32)
        for idx, val in enumerate(energies):
            if val >= 0.75 * peak:
                emb[idx] = 1.0
        norm = float(np.linalg.norm(emb))
        return (emb / norm).astype(np.float32) if norm > 1e-6 else None


def test_cli_json_with_enroll_flags_and_overlap(tmp_path, monkeypatch, capsys):
    stub = _ToneStubRecognizer()
    monkeypatch.setattr("scripts.test_diarization.SpeakerRecognizer", lambda: stub)

    alice_wav = tmp_path / "alice.wav"
    bob_wav = tmp_path / "bob.wav"
    write_take_wav(alice_wav, _tone(220.0, 2.0), sr=SAMPLE_RATE)
    write_take_wav(bob_wav, _tone(440.0, 2.0), sr=SAMPLE_RATE)

    # 0.0-2.0s Alice, 2.6-4.6s Bob, 5.2-7.2s Alice+Bob overlap
    meeting = np.concatenate([
        _tone(220.0, 2.0),
        _silence(0.6),
        _tone(440.0, 2.0),
        _silence(0.6),
        _tone(220.0, 2.0, amp=0.18) + _tone(440.0, 2.0, amp=0.18),
    ])
    meeting_wav = tmp_path / "meeting.wav"
    write_take_wav(meeting_wav, meeting, sr=SAMPLE_RATE)

    gt_json = tmp_path / "gt.json"
    gt_json.write_text(
        json.dumps([
            {"speaker": "Alice", "start": 0.0, "end": 2.0},
            {"speaker": "Bob", "start": 2.6, "end": 4.6},
            {"speaker": "Alice", "start": 5.2, "end": 7.2},
            {"speaker": "Bob", "start": 5.2, "end": 7.2},
        ]),
        encoding="utf-8",
    )

    rc = main([
        str(meeting_wav),
        str(gt_json),
        "--enroll",
        f"Alice={alice_wav}",
        "--enroll",
        f"Bob={bob_wav}",
    ])
    assert rc == 0

    out = capsys.readouterr().out
    assert "=== PREDICTED SEGMENTS ===" in out
    assert "=== SEGMENT-BY-SEGMENT (GROUND TRUTH vs PREDICTED) ===" in out
    assert "=== PER-SPEAKER ACCURACY ===" in out
    assert "=== SUMMARY ===" in out
    assert "Alice" in out
    assert "Bob" in out
    assert OVERLAPPING_LABEL in out
    assert "Segment accuracy:       100.0% (4 / 4)" in out
    assert "Overlap count:          predicted=1, ground_truth=1" in out


def test_rttm_ground_truth_and_voiceprints_dir_continuous_turns(tmp_path):
    stub = _ToneStubRecognizer()
    vp_dir = tmp_path / "voiceprints"
    _, err1 = save_team_voiceprint("Alice", _tone(220.0, 2.0), recognizer=stub, base_dir=vp_dir)
    _, err2 = save_team_voiceprint("Bob", _tone(440.0, 2.0), recognizer=stub, base_dir=vp_dir)
    assert err1 == "" and err2 == ""

    # Continuous speech without silence gaps: 0-2.5s Alice, 2.5-5.0s Bob, 5.0-7.5s Alice
    meeting = np.concatenate([
        _tone(220.0, 2.5),
        _tone(440.0, 2.5),
        _tone(220.0, 2.5),
    ])
    meeting_wav = tmp_path / "continuous.wav"
    write_take_wav(meeting_wav, meeting, sr=SAMPLE_RATE)

    rttm = tmp_path / "labels.rttm"
    rttm.write_text(
        "\n".join([
            "# NIST RTTM reference",
            "SPEAKER continuous 1 0.00 2.50 <NA> <NA> Alice <NA> <NA>",
            "NON-SPEECH continuous 1 2.50 0.00 <NA> <NA> <NA> <NA> <NA>",
            "SPEAKER continuous 1 2.50 2.50 <NA> <NA> Bob <NA> <NA>",
            "SPEAKER continuous 1 5.00 2.50 <NA> <NA> Alice <NA> <NA>",
        ]),
        encoding="utf-8",
    )

    ev, report = run_diarization_eval(
        meeting_wav,
        rttm,
        voiceprints_dir=vp_dir,
        recognizer=stub,
    )
    assert ev.enrolled_names == ["Alice", "Bob"]
    assert ev.total_segments == 3
    assert ev.correct_segments == 3
    assert ev.segment_accuracy == 1.0
    assert ev.time_weighted_accuracy >= 0.85
    assert ev.predicted_overlap_count == 0
    assert ev.ground_truth_overlap_count == 0
    assert "Alice" in report and "Bob" in report


def test_unsupervised_clustering_maps_anonymous_clusters_to_gt(tmp_path):
    stub = _ToneStubRecognizer()
    meeting = np.concatenate([
        _tone(220.0, 2.0),
        _silence(0.6),
        _tone(440.0, 2.0),
    ])
    meeting_wav = tmp_path / "unsupervised.wav"
    write_take_wav(meeting_wav, meeting, sr=SAMPLE_RATE)

    gt_json = tmp_path / "gt.json"
    gt_json.write_text(
        json.dumps([
            {"speaker": "Host", "start": 0.0, "end": 2.0},
            {"speaker": "Guest", "start": 2.6, "end": 4.6},
        ]),
        encoding="utf-8",
    )

    ev, report = run_diarization_eval(meeting_wav, gt_json, recognizer=stub)
    assert ev.enrolled_names == []
    assert ev.cluster_mapping == {"S1": "Host", "S2": "Guest"}
    assert ev.segment_accuracy == 1.0
    assert ev.time_weighted_accuracy >= 0.90
    assert "Cluster map:  S1 -> Host, S2 -> Guest" in report


def test_partially_enrolled_maps_only_unknown_speakers():
    pred = [
        DiarizedSegment(0.0, 2.0, "Alice", confidence=0.92),
        DiarizedSegment(2.5, 4.5, "U1", confidence=1.0),
    ]
    gt = [
        GroundTruthSegment("Alice", 0.0, 2.0),
        GroundTruthSegment("Bob", 2.5, 4.5),
    ]
    ev = evaluate_diarization(pred, gt, enrolled_names=["Alice"])
    assert ev.cluster_mapping == {"U1": "Bob"}
    assert ev.time_weighted_accuracy == 1.0
    assert ev.segment_accuracy == 1.0


def test_enrolled_mismatch_is_not_masked_by_remapping():
    # Both Alice and Bob were enrolled, yet Alice was missed as U1 / Bob
    pred = [
        DiarizedSegment(0.0, 2.0, "U1", confidence=1.0),
        DiarizedSegment(2.5, 4.5, "Bob", confidence=0.95),
    ]
    gt = [
        GroundTruthSegment("Alice", 0.0, 2.0),
        GroundTruthSegment("Bob", 2.5, 4.5),
    ]
    ev = evaluate_diarization(pred, gt, enrolled_names=["Alice", "Bob"])
    assert ev.cluster_mapping == {}
    assert ev.per_speaker["Alice"].time_accuracy == 0.0
    assert ev.per_speaker["Bob"].time_accuracy == 1.0
    assert ev.time_weighted_accuracy == 0.5
    assert ev.segment_accuracy == 0.5


def test_load_wav_16k_mono_resamples_stereo_wav(tmp_path):
    wav_path = tmp_path / "stereo_44k.wav"
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr  # 1.0s
    mono = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([mono, mono], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0 - 2**-15) * 32768.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())

    loaded = load_wav_16k_mono(wav_path)
    assert loaded.ndim == 1
    assert loaded.dtype == np.float32
    assert len(loaded) == SAMPLE_RATE


def test_cli_and_parser_error_handling(tmp_path, capsys):
    with pytest.raises(ValueError):
        parse_enroll_spec("MissingEquals")
    with pytest.raises(ValueError):
        parse_enroll_spec("=path.wav")
    with pytest.raises(ValueError):
        parse_enroll_spec("Alice=")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('[{"speaker": "Alice", "start": 3.0, "end": 1.0}]', encoding="utf-8")
    with pytest.raises(ValueError):
        load_ground_truth(bad_json)

    bad_rttm = tmp_path / "bad.rttm"
    bad_rttm.write_text("SPEAKER file 1 0.0 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_ground_truth(bad_rttm)

    rc = main([str(tmp_path / "missing.wav"), str(bad_json)])
    assert rc == 1
    assert "Error:" in capsys.readouterr().err

"""Runs on Kaggle (CPU, internet): measure the free Nepali speech sets we could train a
"clone anyone from 5 to 10 sentences" OmniVoice on. Pushed by kaggle_push.py audit.

For each set: clips, hours, sample rate, clip length spread, speakers and gender where the set says,
and a rough noise check per clip (frame levels over 25 ms: speech = 95th percentile, floor = 10th
percentile, SNR = the gap). Writes /kaggle/working/audit.json and 3 example clips per set.

Sets (all public, no login):
  SLR43  Google Nepali TTS, female speakers, CC BY-SA 4.0 (openslr.org/43)
  FLEURS ne_np, read Wikipedia sentences, CC BY 4.0 (huggingface.co/datasets/google/fleurs)
  SLR54  Google Nepali ASR, ~157K utterances, CC BY-SA 4.0 (openslr.org/54): one of 16 zips measured,
         speakers and utterance counts from the full utt_spk_text.tsv
"""

import csv
import io
import json
import random
import subprocess
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path("/kaggle/working")
TMP = Path("/tmp/audit")
SLR = "https://openslr.trmal.net/resources"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np"
SETS = ("fleurs",)  # which to measure this run (slr43 + slr54 measured in version 1)
csv.field_size_limit(1 << 30)  # FLEURS rows have long phoneme fields


def fetch(url: str) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    dest = TMP / url.rsplit("/", 1)[1]
    if not dest.exists():
        print("download", url, flush=True)
        subprocess.run(["wget", "-q", "-O", str(dest), url], check=True)
    return dest


def levels(audio: np.ndarray, sr: int) -> tuple:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    n = int(0.025 * sr)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return float(np.percentile(db, 95)), float(np.percentile(db, 10)), float(np.abs(audio).max())


def summarize(name: str, clips: list, extra: dict) -> dict:
    secs = np.array([c["secs"] for c in clips])
    snr = np.array([c["speech_db"] - c["floor_db"] for c in clips])
    res = {"clips_measured": len(clips), "hours_measured": round(float(secs.sum() / 3600), 2),
           "sample_rates": dict(Counter(c["sr"] for c in clips)),
           "clip_secs_p10_p50_p90": [round(float(np.percentile(secs, q)), 1) for q in (10, 50, 90)],
           "floor_db_p50": round(float(np.median([c["floor_db"] for c in clips])), 1),
           "snr_db_p10_p50_p90": [round(float(np.percentile(snr, q)), 1) for q in (10, 50, 90)],
           "share_snr_ge_40": round(float(np.mean(snr >= 40)), 3), "share_snr_lt_25": round(float(np.mean(snr < 25)), 3),
           "share_clipped": round(float(np.mean([c["peak"] >= 0.999 for c in clips])), 3), **extra}
    print(name, json.dumps(res, ensure_ascii=False), flush=True)
    return res


def measure(data: bytes, name: str) -> dict:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    speech, floor, peak = levels(audio, sr)
    return {"name": name, "sr": sr, "secs": len(audio) / sr, "speech_db": speech, "floor_db": floor, "peak": peak}


def keep_examples(tag: str, items: list) -> None:
    d = OUT / "examples" / tag
    d.mkdir(parents=True, exist_ok=True)
    for name, data in items:
        (d / Path(name).name).write_bytes(data)


def slr43() -> dict:
    z = zipfile.ZipFile(fetch(f"{SLR}/43/ne_np_female.zip"))
    wavs = [n for n in z.namelist() if n.endswith(".wav")]
    clips = [measure(z.read(n), n) for n in wavs]
    spk = Counter(Path(n).name.split("_")[1] if Path(n).name.count("_") >= 2 else Path(n).name.split("_")[0] for n in wavs)
    keep_examples("slr43", [(n, z.read(n)) for n in random.Random(0).sample(wavs, 3)])
    return summarize("slr43", clips, {"speakers_from_filenames": len(spk), "clips_per_speaker": sorted(spk.values()),
                                      "example_names": wavs[:3]})


def fleurs() -> dict:
    out = {}
    for split in ("train", "dev", "test"):
        rows = list(csv.reader(open(fetch(f"{FLEURS}/{split}.tsv"), encoding="utf-8"), delimiter="\t",
                               quoting=csv.QUOTE_NONE))
        gender = {r[1]: r[6] for r in rows if len(r) > 6}
        sentences = len({r[0] for r in rows})
        tar = tarfile.open(fetch(f"{FLEURS}/audio/{split}.tar.gz"))
        clips, examples = [], []
        for m in tar:
            if m.name.endswith(".wav"):
                data = tar.extractfile(m).read()
                c = measure(data, m.name)
                c["gender"] = gender.get(Path(m.name).name, "?")
                clips.append(c)
                if len(examples) < 3 and split == "dev":
                    examples.append((m.name, data))
        if examples:
            keep_examples("fleurs", examples)
        g = Counter(c["gender"] for c in clips)
        hours_by_gender = {k: round(sum(c["secs"] for c in clips if c["gender"] == k) / 3600, 2) for k in g}
        out[split] = summarize(f"fleurs-{split}", clips, {"distinct_sentences": sentences, "clips_by_gender": dict(g),
                                                          "hours_by_gender": hours_by_gender})
    return out


def slr54() -> dict:
    rows = list(csv.reader(open(fetch(f"{SLR}/54/utt_spk_text.tsv"), encoding="utf-8"), delimiter="\t",
                           quoting=csv.QUOTE_NONE))
    per_spk = Counter(r[1] for r in rows)
    z = zipfile.ZipFile(fetch(f"{SLR}/54/asr_nepali_0.zip"))
    names = [n for n in z.namelist() if n.endswith((".flac", ".wav"))]
    clips = [measure(z.read(n), n) for n in names]
    keep_examples("slr54", [(n, z.read(n)) for n in random.Random(0).sample(names, 3)])
    measured = summarize("slr54-zip0", clips, {})
    hours_all = measured["hours_measured"] * len(rows) / max(1, len(clips))
    counts = np.array(sorted(per_spk.values()))
    return {**measured, "utterances_all": len(rows), "speakers_all": len(per_spk),
            "est_hours_all": round(hours_all, 1), "utts_per_speaker_p10_p50_p90": [int(np.percentile(counts, q)) for q in (10, 50, 90)],
            "speakers_with_50plus_utts": int((counts >= 50).sum())}


def main():
    res = {}
    for name, fn in [(n, f) for n, f in (("slr43", slr43), ("fleurs", fleurs), ("slr54", slr54)) if n in SETS]:
        try:
            res[name] = fn()
        except Exception as e:  # one broken source should not lose the others
            res[name] = {"error": f"{type(e).__name__}: {e}"}
            print(name, "FAILED", e, flush=True)
        (OUT / "audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

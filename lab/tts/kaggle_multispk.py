"""Runs on Kaggle (GPU, internet): a first try at "clone anyone from a few sentences" in Nepali.
Pushed by kaggle_push.py multispk.

1. Data: FLEURS ne_np train (16 kHz, men and women) + SLR43 (48 kHz, 18 women) minus 2 held-out
   SLR43 speakers. Validation: 40 FLEURS dev clips. Raw transcriptions (with punctuation).
2. Tokenize with the Higgs tokenizer on the GPU (24 kHz, as prepare_omnivoice_data.py), into shards.
3. LoRA with finetune_omnivoice.py, unchanged.
4. Test on voices it never saw: the 2 held-out SLR43 women and 4 SLR54 speakers (SLR54 is not used in
   training). Each reference is 3 of that speaker's clips joined (about 10 s, transcripts joined),
   like a new user reading a few sentences. TEST_LINES said by the base model and by the best
   checkpoint. Also measured: share of output energy above 7 kHz, since FLEURS is 16 kHz audio and
   could teach the model to sound muffled.
Output (small): /kaggle/working/{train.log copy, eval/<speaker>/..., eval/report.json, data_summary.json}
"""

import csv
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ARGS = "__ARGS__"  # finetune_omnivoice.py arguments, a JSON list
MODEL_REPO = "k2-fsa/OmniVoice"
MODEL_REV = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
PIP = ["omnivoice==0.2.1", "transformers==5.20.1"]
SLR = "https://openslr.trmal.net/resources"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np"
LAB = Path("/kaggle/working/lab")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/ms")
MODEL_TMP = Path("/tmp/omnivoice")
SR = 24_000
SHARD = 1000
HOLDOUT_SLR43 = 2
TEST_SLR54 = 4
TEST_LINES = [
    "भोलि बिहान हामी सबै मिलेर नयाँ कार्यालय हेर्न जाँदैछौँ।",
    "तपाईंको नाम र फोन गर्नुको कारण भन्नुहोस्।",
    "उहाँ अहिले बैठकमा हुनुहुन्छ, एक घण्टापछि फोन गर्नुहुनेछ।",
    "सहस अहिले busy हुनुहुन्छ, तपाईंको message छोड्नुहोस्।",
]
csv.field_size_limit(1 << 30)


def sh(*cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def fetch(url: str) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    dest = TMP / url.rsplit("/", 1)[1]
    if not dest.exists():
        sh("wget", "-q", "-O", dest, url)
    return dest


def find(marker: str) -> Path:
    for p in Path("/kaggle/input").rglob(marker):
        return p.parent
    raise SystemExit(f"{marker} not found under /kaggle/input")


def tsv(path: Path) -> list:
    return list(csv.reader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))


def collect() -> tuple:
    """Clip lists: (train, dev, test speakers). Audio files are written under TMP/wav."""
    wav_dir = TMP / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261020)

    # SLR43: speaker = second field of nep_<spk>_<n>.wav
    z = zipfile.ZipFile(fetch(f"{SLR}/43/ne_np_female.zip"))
    text43 = {}
    for n in z.namelist():
        if n.endswith("line_index.tsv"):
            # id<TAB>text, or id<TAB><TAB>text in some of Google's sets: the last non-empty field
            text43 = {r[0]: [f for f in r[1:] if f.strip()][-1] for r in tsv_from_bytes(z.read(n))
                      if any(f.strip() for f in r[1:])}
    by_spk = {}
    for n in z.namelist():
        if n.endswith(".wav"):
            key = Path(n).stem
            by_spk.setdefault(key.split("_")[1], []).append(n)
    mid = sorted(by_spk, key=lambda s: len(by_spk[s]))[len(by_spk) // 2 - 1:][:HOLDOUT_SLR43]  # mid-size speakers
    train, test = [], {}
    for spk, names in by_spk.items():
        for n in names:
            key = Path(n).stem
            if key not in text43:
                continue
            path = wav_dir / f"slr43-{key}.wav"
            path.write_bytes(z.read(n))
            row = {"id": f"slr43-{key}", "audio_path": str(path), "text": text43[key].strip(), "language_id": "npi",
                   "lang": "ne", "speaker": f"slr43-{spk}"}
            (test.setdefault(f"slr43-{spk}", []) if spk in mid else train).append(row)

    # FLEURS: train for training, 40 dev clips for validation
    dev = []
    for split in ("train", "dev"):
        rows = {r[1]: r for r in tsv(fetch(f"{FLEURS}/{split}.tsv")) if len(r) > 6}
        tar = tarfile.open(fetch(f"{FLEURS}/audio/{split}.tar.gz"))
        items = []
        for m in tar:
            name = Path(m.name).name
            if not m.name.endswith(".wav") or name not in rows:
                continue
            path = wav_dir / f"fleurs-{split}-{name}"
            path.write_bytes(tar.extractfile(m).read())
            r = rows[name]
            items.append({"id": f"fleurs-{split}-{Path(name).stem}", "audio_path": str(path), "text": r[2].strip(),
                          "language_id": "npi", "lang": "ne", "speaker": f"fleurs-{r[6].lower()}"})
        if split == "train":
            train += items
        else:
            dev = rng.sample(items, 40)

    # SLR54: test speakers only. 4 speakers with the most clips in the first zip
    meta54 = {r[0]: (r[1], r[2]) for r in tsv(fetch(f"{SLR}/54/utt_spk_text.tsv")) if len(r) > 2}
    z54 = zipfile.ZipFile(fetch(f"{SLR}/54/asr_nepali_0.zip"))
    names54 = [n for n in z54.namelist() if n.endswith((".flac", ".wav")) and Path(n).stem in meta54]
    per = {}
    for n in names54:
        per.setdefault(meta54[Path(n).stem][0], []).append(n)
    for spk in sorted(per, key=lambda s: -len(per[s]))[:TEST_SLR54]:
        for n in per[spk][:12]:
            path = wav_dir / f"slr54-{Path(n).name}"
            path.write_bytes(z54.read(n))
            test.setdefault(f"slr54-{spk}", []).append({"id": f"slr54-{Path(n).stem}", "audio_path": str(path),
                                                         "text": meta54[Path(n).stem][1].strip(), "lang": "ne"})
    return train, dev, test


def tsv_from_bytes(b: bytes) -> list:
    return list(csv.reader(io.StringIO(b.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE))


def tokenize_split(rows: list, split: str, extractor, tokenizer, root: Path) -> None:
    import numpy as np
    import torch
    from omnivoice.utils.audio import load_audio

    d = root / "tokens" / split
    (d / "audios").mkdir(parents=True, exist_ok=True)
    (d / "txts").mkdir(parents=True, exist_ok=True)
    lines, t0 = [], time.perf_counter()
    for s in range(0, len(rows), SHARD):
        tar_path, jsonl_path = d / "audios" / f"shard-{s // SHARD:06d}.tar", d / "txts" / f"shard-{s // SHARD:06d}.jsonl"
        total, n = 0.0, 0
        with tarfile.open(tar_path, "w") as tar, open(jsonl_path, "w", encoding="utf-8") as jf:
            for r in rows[s:s + SHARD]:
                try:
                    wav = torch.from_numpy(load_audio(r["audio_path"], SR))
                except Exception as e:
                    print("skip", r["id"], e, flush=True)
                    continue
                secs = wav.shape[1] / SR
                if not 1.0 <= secs <= 25.0:
                    continue
                wav = wav / (wav.abs().max() + 1e-7) * 0.9
                with torch.inference_mode():
                    inputs = extractor(raw_audio=wav.squeeze(0).numpy(), sampling_rate=SR, return_tensors="pt")
                    codes = tokenizer.encode(inputs["input_values"].to("cuda")).audio_codes.squeeze(0).cpu()
                buf = io.BytesIO()
                np.save(buf, codes.to(torch.int16).numpy())
                info = tarfile.TarInfo(f"{r['id']}.npy")
                info.size = buf.tell()
                buf.seek(0)
                tar.addfile(info, buf)
                jf.write(json.dumps({**r, "num_tokens": int(codes.shape[1]), "audio_duration": round(secs, 3)},
                                    ensure_ascii=False) + "\n")
                total += secs
                n += 1
        lines.append(f"{tar_path} {jsonl_path} {n} {total:.3f}")
        print(f"{split}: {s + n} clips tokenized, {time.perf_counter() - t0:.0f} s", flush=True)
    (d / "data.lst").write_text("\n".join(lines) + "\n")


def joined_reference(rows: list, dest: Path) -> tuple:
    """3 clips of one speaker, 0.3 s apart, as one reference, and their transcripts joined."""
    import numpy as np
    from omnivoice.utils.audio import load_audio
    import soundfile as sf

    picks = [r for r in rows if 2.0 <= len(load_audio(r["audio_path"], SR)[0]) / SR <= 6.0][:3] or rows[:3]
    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    parts = []
    for r in picks:
        parts += [load_audio(r["audio_path"], SR)[0], gap]
    sf.write(dest, np.concatenate(parts[:-1]), SR)
    return dest, " ".join(r["text"] for r in picks), [r["id"] for r in picks]


def high_band_share(audio, sr) -> float:
    import numpy as np

    spec = np.abs(np.fft.rfft(audio.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    return float(spec[freqs >= 7000].sum() / (spec.sum() + 1e-12))


def evaluate(test: dict, best: Path) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    sys.path.insert(0, str(CODE / "lab" / "tts"))
    from omnivoice_ft import load_base, load_finetuned

    ev = OUT / "eval"
    ev.mkdir(exist_ok=True)
    refs = {}
    for spk, rows in test.items():
        (ev / spk).mkdir(exist_ok=True)
        refs[spk] = joined_reference(rows, ev / spk / "reference.wav")
    report = {"lines": TEST_LINES, "speakers": {s: {"ref_ids": r[2], "ref_text": r[1]} for s, r in refs.items()}}
    for name, loader in (("base", lambda: load_base("cuda", torch.float16)),
                         ("trained", lambda: load_finetuned(best, "cuda", torch.float16)[0])):
        model = loader()
        for spk, (wav, text, _) in refs.items():
            prompt = model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=text)
            shares = []
            for i, line in enumerate(TEST_LINES, 1):
                torch.manual_seed(0)
                audio = model.generate(text=line, language="npi", voice_clone_prompt=prompt)[0]
                audio = audio.squeeze().float().cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio).squeeze()
                sf.write(ev / spk / f"{name}-{i}.wav", audio, model.sampling_rate)
                shares.append(high_band_share(audio, model.sampling_rate))
            report["speakers"][spk][f"{name}_high_band"] = round(float(np.mean(shares)), 4)
            ref_audio, ref_sr = sf.read(wav)
            report["speakers"][spk]["reference_high_band"] = round(high_band_share(ref_audio, ref_sr), 4)
        del model
        torch.cuda.empty_cache()
    (ev / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


CODE = None


def main():
    global CODE
    sh("nvidia-smi")
    sh(sys.executable, "-m", "pip", "install", "-q", *PIP)
    voice, CODE = find("voice_ft.json"), find("lab_code.json")

    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_REPO, revision=MODEL_REV, local_dir=str(MODEL_TMP))
    (LAB / "tts" / "models").mkdir(parents=True, exist_ok=True)
    link = LAB / "tts" / "models" / "omnivoice"
    if not link.exists():
        link.symlink_to(MODEL_TMP)
    refs_dir = LAB / "tts" / "bakeoff" / "refs"  # the training script's listening samples use Sahas's refs
    refs_dir.mkdir(parents=True, exist_ok=True)
    refs = json.loads((voice / "refs" / "refs.json").read_text(encoding="utf-8"))
    for lang, r in refs.items():
        r["wav"] = str(voice / "refs" / f"{lang}.wav")
    (refs_dir / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    os.environ["JUSTNOTES_LAB"] = str(LAB)

    try:
        t = time.perf_counter()
        train, dev, test = collect()
        summary = {"train_clips": len(train), "dev_clips": len(dev),
                   "train_speakers_by_source": {s: sum(r["speaker"].startswith(s) for r in train) for s in ("slr43", "fleurs-male", "fleurs-female")},
                   "test_speakers": {s: len(r) for s, r in test.items()}, "collect_s": round(time.perf_counter() - t)}
        print(json.dumps(summary), flush=True)
        if not summary["train_speakers_by_source"]["slr43"] or len(test) < 3:
            raise SystemExit("SLR43 transcripts or test speakers missing: check the data layout")

        from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

        tok_path = str(MODEL_TMP / "audio_tokenizer")
        extractor = AutoFeatureExtractor.from_pretrained(tok_path)
        tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(tok_path, device_map="cuda").eval()
        data = TMP / "data"
        t = time.perf_counter()
        random.Random(0).shuffle(train)
        tokenize_split(train, "train", extractor, tokenizer, data)
        tokenize_split(dev, "dev", extractor, tokenizer, data)
        summary["tokenize_s"] = round(time.perf_counter() - t)
        del tokenizer
        (OUT / "data_summary.json").write_text(json.dumps(summary, indent=1))

        args = json.loads(ARGS)
        run = args[args.index("--run") + 1]
        env = dict(os.environ, HF_HOME="/tmp/hf", PYTHONUNBUFFERED="1")
        subprocess.run([sys.executable, str(CODE / "lab" / "tts" / "finetune_omnivoice.py"), *args, "--data", str(data),
                        "--device", "cuda"], check=True, env=env, cwd=str(CODE))
        evaluate(test, LAB / "tts" / "finetune" / "omnivoice" / "runs" / run / "best")
    finally:
        link.unlink()


if __name__ == "__main__":
    main()

"""Turn Sahas's TRAIN clips into OmniVoice's fine-tuning format, with a fixed validation split.

    ~/Documents/JustNotes-lab/tts/envs/omnivoice/bin/python lab/tts/prepare_omnivoice_data.py [--out DIR]

Reads ~/Documents/JustNotes-lab/voice/step1/dataset/metadata.jsonl and wavs/<id>.wav (48 kHz 24-bit).
Only set == "train" rows are used; test rows are never read, and the script stops if one slips through.

What OmniVoice expects (docs/data_preparation.md, scripts/extract_audio_tokens.py in the 0.2.1 clone):
  input JSONL  {"id", "audio_path", "text", "language_id"}  ->  audio tokenized ahead of training by the
  Higgs audio tokenizer (24 kHz, 25 frames/s, 8 codebooks) into WebDataset shards:
  tokens/<split>/audios/shard-000000.tar   (<id>.npy, int16 [8, T])
  tokens/<split>/txts/shard-000000.jsonl   (labels: id, text, language_id, ...)
  tokens/<split>/data.lst                  (<tar> <jsonl> <count> <seconds>)
  data_config.json                         ({"train": [...], "dev": [...]}, as examples/config/)
Audio is prepared the way upstream does it: resample to 24 kHz with torchaudio, peak-normalise to 0.9,
DAC feature extractor, Higgs encoder on the CPU (it does not support MPS).

language_id: ne -> "npi", en -> "en", mixed -> "npi" (same map as run_omnivoice.py; "ne" is not an
OmniVoice id and would fall back to no language).

Validation: 8 clips carved from TRAIN (4 ne, 2 en, 2 mixed; single sentences 3-10 s; not the three
bake-off reference clips), picked with a fixed seed so every run uses the same ones.
Also decodes two clips' tokens back to audio (roundtrip/) to hear the tokenizer's ceiling.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnivoice_ft import DATASET, FT_ROOT, LANG, MODEL_DIR, REFS  # noqa: E402  (sets offline env first)

import numpy as np  # noqa: E402
import torch  # noqa: E402

VAL_QUOTA = {"ne": 4, "en": 2, "mixed": 2}
SEED = 20261020
SR = 24_000


def pick_validation(train: list, refs: set) -> list:
    rng = random.Random(SEED)
    out = []
    for lang, n in VAL_QUOTA.items():
        pool = sorted(m["id"] for m in train
                      if m["lang"] == lang and "para" not in m["id"] and 3.0 <= m["secs"] <= 10.0 and m["id"] not in refs)
        out += sorted(rng.sample(pool, n))
    return out


def tokenize(rows: list, extractor, tokenizer) -> list:
    from omnivoice.utils.audio import load_audio

    out = []
    for i, r in enumerate(rows, 1):
        wav = torch.from_numpy(load_audio(r["audio_path"], SR))  # (1, T) float32, 24 kHz
        wav = wav / (wav.abs().max() + 1e-7) * 0.9  # as JsonlDatasetReader(normalize_audio=True)
        with torch.inference_mode():
            inputs = extractor(raw_audio=wav.squeeze(0).numpy(), sampling_rate=SR, return_tensors="pt")
            codes = tokenizer.encode(inputs["input_values"]).audio_codes.squeeze(0)
        assert codes.dim() == 2 and codes.size(0) == 8, codes.shape
        out.append((r, codes.to(torch.int16).numpy(), wav.shape[1] / SR))
        if i % 20 == 0 or i == len(rows):
            print(f"  tokenized {i}/{len(rows)}", flush=True)
    return out


def write_split(root: Path, split: str, items: list) -> Path:
    d = root / "tokens" / split
    (d / "audios").mkdir(parents=True, exist_ok=True)
    (d / "txts").mkdir(parents=True, exist_ok=True)
    tar_path, jsonl_path = d / "audios" / "shard-000000.tar", d / "txts" / "shard-000000.jsonl"
    total = 0.0
    with tarfile.open(tar_path, "w") as tar, open(jsonl_path, "w", encoding="utf-8") as jf:
        for r, codes, secs in items:
            buf = io.BytesIO()
            np.save(buf, codes)
            info = tarfile.TarInfo(f"{r['id']}.npy")
            info.size = buf.tell()
            info.mtime = int(time.time())
            buf.seek(0)
            tar.addfile(info, buf)
            label = {**r, "num_tokens": int(codes.shape[1]), "audio_duration": round(secs, 3)}
            jf.write(json.dumps(label, ensure_ascii=False) + "\n")
            total += secs
    lst = d / "data.lst"
    lst.write_text(f"{tar_path} {jsonl_path} {len(items)} {total:.3f}\n", encoding="utf-8")
    return lst


def table(rows: list) -> dict:
    out = {}
    for lang in ("ne", "en", "mixed"):
        sel = [r for r in rows if r["lang"] == lang]
        out[lang] = {"clips": len(sel), "minutes": round(sum(r["secs"] for r in sel) / 60, 2)}
    out["all"] = {"clips": len(rows), "minutes": round(sum(r["secs"] for r in rows) / 60, 2)}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(FT_ROOT / "data"))
    p.add_argument("--roundtrip", type=int, default=2, help="decode this many validation clips back to audio")
    args = p.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    meta_path = DATASET / "metadata.jsonl"
    meta = [json.loads(s) for s in meta_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    test_ids = {m["id"] for m in meta if m["set"] != "train"}
    test_texts = {m["text"].strip() for m in meta if m["set"] != "train"}
    train = [m for m in meta if m["set"] == "train"]
    refs = {v["id"] for v in json.loads(REFS.read_text(encoding="utf-8")).values()}

    val_ids = set(pick_validation(train, refs))
    rows = {"train": [], "dev": []}
    for m in train:
        r = {"id": m["id"], "audio_path": str(DATASET / "wavs" / f"{m['id']}.wav"), "text": m["text"].strip(),
             "language_id": LANG[m["lang"]], "lang": m["lang"], "secs": m["secs"]}
        rows["dev" if m["id"] in val_ids else "train"].append(r)

    # Hard guards: nothing from the test set, no overlap between train and validation
    for split, rs in rows.items():
        for r in rs:
            if r["id"] in test_ids or r["id"].startswith("test") or r["text"] in test_texts:
                raise SystemExit(f"refusing: {r['id']} in {split} is (or reads like) a test clip")
            if not Path(r["audio_path"]).is_file():
                raise SystemExit(f"missing audio {r['audio_path']}")
    assert not ({r["id"] for r in rows["train"]} & {r["id"] for r in rows["dev"]})

    man = out / "manifests"
    man.mkdir(exist_ok=True)
    for split, rs in rows.items():
        (man / f"{split}_raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs),
                                                encoding="utf-8")

    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

    tok_path = str(MODEL_DIR / "audio_tokenizer")
    extractor = AutoFeatureExtractor.from_pretrained(tok_path)
    tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(tok_path, device_map="cpu").eval()

    t0 = time.perf_counter()
    lists, tokens = {}, {}
    for split, rs in rows.items():
        print(f"{split}: {len(rs)} clips", flush=True)
        tokens[split] = tokenize(rs, extractor, tokenizer)
        lists[split] = write_split(out, split, tokens[split])
    tok_s = time.perf_counter() - t0

    (out / "data_config.json").write_text(json.dumps(
        {"train": [{"language_id": "npi+en", "manifest_path": [str(lists["train"])], "repeat": 1}],
         "dev": [{"language_id": "npi+en", "manifest_path": [str(lists["dev"])], "repeat": 1}]}, indent=1),
        encoding="utf-8")

    # Tokenizer ceiling: decode a couple of validation clips back to audio
    from common import write_wav

    rt = out / "roundtrip"
    rt.mkdir(exist_ok=True)
    for r, codes, _ in tokens["dev"][: args.roundtrip]:
        with torch.inference_mode():
            audio = tokenizer.decode(torch.from_numpy(codes.astype(np.int64)).unsqueeze(0)).audio_values[0]
        write_wav(rt / f"{r['id']}.wav", audio.squeeze().numpy(), SR)

    n_tok = {s: int(sum(c.shape[1] for _, c, _ in tokens[s])) for s in tokens}
    summary = {
        "source": str(meta_path), "source_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
        "test_clips_excluded": len(test_ids), "validation_ids": sorted(val_ids), "reference_clips_kept_in_train": sorted(refs),
        "train": table(rows["train"]), "dev": table(rows["dev"]), "audio_tokens": n_tok,
        "tokenize_seconds": round(tok_s, 1), "data_config": str(out / "data_config.json"),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nTest clips excluded: {len(test_ids)} (none written)")
    print(f"Validation ids: {', '.join(sorted(val_ids))}")
    for split in ("train", "dev"):
        print(f"{split:5s}", "  ".join(f"{k}: {v['clips']} clips {v['minutes']} min" for k, v in summary[split].items()),
              f"  audio tokens: {n_tok[split]}")
    print(f"Tokenized in {tok_s:.0f} s. Wrote {out}")


if __name__ == "__main__":
    main()

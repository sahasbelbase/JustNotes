"""Belbase step 1, on Kaggle (GPU T4 x2): build Belbase-init from AI4Bharat's Nepali IndicConformer, and prove it
still transcribes Nepali exactly as well as Kriti before any training.

Belbase is one Nepali + English (code-switching) speech model. Standard NeMo, aggregate tokenizer:
  ids 0..255    AI4Bharat's Nepali SentencePiece pieces (their trained rows are copied)
  ids 256..511  a new English SentencePiece (LibriSpeech dev-clean text, CC BY 4.0), rows start switched off
  id  512       blank
Source checkpoint (private Kaggle dataset sahasbelbase/belbase-base-indicconformer-ne): MIT (c) AI4Bharat, a
multilingual-head model (22 languages x 256 pieces in the decoder embedding and CTC layer, one joint head per
language). Its encoder, prediction LSTM and joint projections are copied whole; for the vocabulary-sized layers the
Nepali slice and the blank row are copied.

Parity: Belbase-init and Kriti (the app's ONNX decoder) on PARITY_CLIPS held-out FLEURS Nepali test clips; the
character error must match within PARITY_TOLERANCE, else the build is wrong and nothing is saved.
Writes /kaggle/working/belbase-init.nemo and belbase_surgery.json.
"""

import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
import urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
TMP = Path("/tmp/belbase")
BASE = next(Path("/kaggle/input").rglob("indicconformer_stt_ne_hybrid_rnnt_large.nemo"))
EN_PIECES = 256
PARITY_CLIPS = 150
PARITY_TOLERANCE = 0.005
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np"
LIBRI_DEV = ["https://openslr.trmal.net/resources/12/dev-clean.tar.gz", "https://www.openslr.org/resources/12/dev-clean.tar.gz"]
KRITI = "https://github.com/sahasbelbase/kriti/releases/download/onnx-v1"
APP = "https://raw.githubusercontent.com/sahasbelbase/JustNotes/main/just_notes/stt/kriti_onnx.py"
REPORT = {"steps": []}


def log(*a):
    print(*a, flush=True)


def step(name, **info):
    REPORT["steps"].append({"step": name, **info})
    (OUT / "belbase_surgery.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("STEP", name, json.dumps(info, ensure_ascii=False, default=str)[:2000])


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


def fetch(urls, name):
    TMP.mkdir(parents=True, exist_ok=True)
    dest = TMP / name
    if dest.exists():
        return dest
    for url in [urls] if isinstance(urls, str) else urls:
        try:
            sh(f"wget -q -O {dest} {url}")
            return dest
        except Exception as e:
            log("failed", url, e)
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"download failed: {name}")


# ── 1. Install NeMo and unpack the source ─────────────────────────────────────

def install():
    t = time.time()
    sh(f"{sys.executable} -m pip install -q 'nemo_toolkit[asr]' sentencepiece soundfile")
    import nemo

    step("install", nemo=nemo.__version__, sec=round(time.time() - t))


def unpack():
    d = TMP / "base"
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BASE) as t:
        t.extractall(d)
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(d / "model_config.yaml")
    langs = list(cfg.tokenizer.langs.keys())
    ne = cfg.tokenizer.langs.ne
    ne_model = d / str(ne.model_path).replace("nemo:", "")
    show = {k: OmegaConf.to_container(cfg[k], resolve=False) for k in ("decoder", "joint", "aux_ctc") if k in cfg}
    for k in ("decoder", "joint"):
        show.get(k, {}).pop("vocabulary", None)
    if "aux_ctc" in show:
        show["aux_ctc"].get("decoder", {}).pop("vocabulary", None)
    step("unpack", langs=langs, ne_index=langs.index("ne"), ne_tokenizer=str(ne_model), target=cfg.get("target"),
         top_keys=list(cfg.keys()), sections=show)
    return d, cfg, langs, ne_model


# ── 2. English tokenizer ──────────────────────────────────────────────────────

def english_tokenizer():
    import sentencepiece as spm

    tar = tarfile.open(fetch(LIBRI_DEV, "dev-clean.tar.gz"))
    lines = []
    for m in tar:
        if m.name.endswith(".trans.txt"):
            for line in tar.extractfile(m).read().decode().splitlines():
                lines.append(line.split(" ", 1)[1].lower())
    corpus = TMP / "en_corpus.txt"
    corpus.write_text("\n".join(lines), encoding="utf-8")
    d = TMP / "tok_en"
    d.mkdir(exist_ok=True)
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(d / "tokenizer"), vocab_size=EN_PIECES,
                                   model_type="bpe", character_coverage=1.0, bos_id=-1, eos_id=-1, unk_id=0)
    vocab = [l.split("\t")[0] for l in (d / "tokenizer.vocab").read_text(encoding="utf-8").splitlines()]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    step("english_tokenizer", sentences=len(lines), pieces=len(vocab), sample=vocab[:30])
    return d


def nepali_tokenizer_dir(ne_model: Path):
    import sentencepiece as spm

    d = TMP / "tok_ne"
    d.mkdir(exist_ok=True)
    (d / "tokenizer.model").write_bytes(ne_model.read_bytes())
    sp = spm.SentencePieceProcessor(model_file=str(d / "tokenizer.model"))
    vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    step("nepali_tokenizer", pieces=len(vocab), sample=vocab[:30])
    return d, len(vocab)


# ── 3. Build Belbase-init ─────────────────────────────────────────────────────

FORK_ONLY = ("multisoftmax", "language_masks", "languages", "langs", "return_language_id", "multilingual")


def clean(node):
    """Drop the AI4Bharat-fork-only settings so standard NeMo accepts the config."""
    from omegaconf import DictConfig, ListConfig, open_dict

    if isinstance(node, DictConfig):
        with open_dict(node):
            for k in list(node.keys()):
                if k in FORK_ONLY:
                    del node[k]
                else:
                    clean(node[k])
    elif isinstance(node, ListConfig):
        for v in node:
            clean(v)


def build(base_dir, base_cfg, langs, tok_ne, n_ne, tok_en):
    import torch
    from omegaconf import OmegaConf, open_dict
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
    clean(cfg)
    n_vocab = n_ne + EN_PIECES
    with open_dict(cfg):
        cfg.target = "nemo.collections.asr.models.EncDecHybridRNNTCTCBPEModel"
        cfg.tokenizer = {"type": "agg", "langs": {"ne": {"dir": str(tok_ne), "type": "bpe"},
                                                  "en": {"dir": str(tok_en), "type": "bpe"}}}
        cfg.decoder.vocab_size = n_vocab
        cfg.joint.num_classes = n_vocab
        cfg.joint.vocabulary = None
        cfg.decoder.pop("vocabulary", None)
        if "aux_ctc" in cfg:
            cfg.aux_ctc.decoder.num_classes = n_vocab
            cfg.aux_ctc.decoder.vocabulary = None
        for split in ("train_ds", "validation_ds", "test_ds"):
            if split in cfg:
                cfg[split].manifest_filepath = None
                cfg[split].pop("is_tarred", None)
    model = EncDecHybridRNNTCTCBPEModel(cfg=cfg)
    sd_new = model.state_dict()

    ckpt = torch.load(base_dir / "model_weights.ckpt", map_location="cpu")
    sd_old = ckpt.get("state_dict", ckpt)
    off = langs.index("ne") * 256
    blank_old = sd_old["decoder.prediction.embed.weight"].shape[0] - 1
    copied, sliced, fresh = [], [], []
    with torch.no_grad():
        for k, v in sd_new.items():
            if k == "decoder.prediction.embed.weight":
                w = v.clone()
                w[:n_ne] = sd_old[k][off: off + n_ne]
                w[n_ne:n_vocab].normal_(0, 0.02)
                w[n_vocab] = sd_old[k][blank_old]
                sd_new[k] = w
                sliced.append(k)
            elif k.startswith("joint.joint_net.") and k.endswith(("weight", "bias")) and v.shape[0] == n_vocab + 1:
                kind = k.rsplit(".", 1)[1]
                old = sd_old[f"joint.joint_net.2.ne.{kind}"]  # 257 rows: 256 Nepali pieces + blank
                w = v.clone()
                if kind == "weight":
                    w[:n_ne] = old[:n_ne]
                    w[n_ne:n_vocab].normal_(0, 0.02)
                    w[n_vocab] = old[n_ne]
                else:
                    w[:n_ne] = old[:n_ne]
                    w[n_ne:n_vocab] = -10.0  # English switched off until training turns it on
                    w[n_vocab] = old[n_ne]
                sd_new[k] = w
                sliced.append(k)
            elif k.startswith("ctc_decoder.decoder_layers.0."):
                old = sd_old[k]
                w = v.clone()
                w[:n_ne] = old[off: off + n_ne]
                if k.endswith("bias"):
                    w[n_ne:n_vocab] = -10.0
                else:
                    w[n_ne:n_vocab].normal_(0, 0.02)
                w[n_vocab] = old[blank_old]
                sd_new[k] = w
                sliced.append(k)
            elif k in sd_old and sd_old[k].shape == v.shape:
                sd_new[k] = sd_old[k]
                copied.append(k)
            else:
                fresh.append(k)
    model.load_state_dict(sd_new)
    step("build", vocab=n_vocab, blank=n_vocab, ne_offset=off, copied=len(copied), sliced=sliced, fresh=fresh,
         params=sum(p.numel() for p in model.parameters()))
    return model


# ── 4. Parity with Kriti ──────────────────────────────────────────────────────

NE_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def chars(text):
    t = unicodedata.normalize("NFC", text).translate(NE_DIGITS).lower()
    return "".join(re.findall(r"[\u0900-\u0963\u0966-\u097F]+|[a-z]+|\d+", t))


def cer(refs, hyps):
    import editdistance

    e = sum(editdistance.eval(chars(r), chars(h)) for r, h in zip(refs, hyps))
    return round(e / max(1, sum(len(chars(r)) for r in refs)), 4)


def parity(model):
    import csv
    import soundfile as sf
    import numpy as np

    sh(f"{sys.executable} -m pip install -q editdistance onnxruntime")
    csv.field_size_limit(1 << 30)
    rows = list(csv.reader(open(fetch(f"{FLEURS}/test.tsv", "fleurs_test.tsv"), encoding="utf-8"), delimiter="\t",
                           quoting=csv.QUOTE_NONE))
    text = {r[1]: r[2] for r in rows if len(r) > 2}
    tar = tarfile.open(fetch(f"{FLEURS}/audio/test.tar.gz", "fleurs_test.tar.gz"))
    wav_dir = TMP / "fleurs_test"
    wav_dir.mkdir(exist_ok=True)
    files = []
    for m in tar:
        name = Path(m.name).name
        if name.endswith(".wav") and name in text:
            p = wav_dir / name
            p.write_bytes(tar.extractfile(m).read())
            files.append(p)
    pick = random.Random(0).sample(sorted(files), min(PARITY_CLIPS, len(files)))
    refs = [text[p.name] for p in pick]

    model = model.cuda().eval() if __import__("torch").cuda.is_available() else model.eval()
    model.change_decoding_strategy(decoder_type="rnnt")
    t = time.time()
    out = model.transcribe([str(p) for p in pick], batch_size=16)
    out = out[0] if isinstance(out, tuple) else out
    hyp_b = [o.text if hasattr(o, "text") else str(o) for o in out]
    sec_b = round(time.time() - t, 1)

    kd = TMP / "kriti"
    kd.mkdir(exist_ok=True)
    for f in ("encoder.onnx", "decoder.onnx", "joint.onnx", "model_config.json", "tokens.json", "punctuation_head.json"):
        if not (kd / f).exists():
            urllib.request.urlretrieve(f"{KRITI}/{f}", kd / f)
    urllib.request.urlretrieve(APP, TMP / "kriti_onnx.py")
    sys.path.insert(0, str(TMP))
    from kriti_onnx import KritiOnnx

    kriti = KritiOnnx(kd, quantized=False, threads=4)
    hyp_k = []
    for p in pick:
        a, sr = sf.read(str(p), dtype="float32")
        hyp_k.append(kriti.transcribe(a if a.ndim == 1 else a.mean(axis=1), danda=False))
    res = {"clips": len(pick), "cer_belbase_init": cer(refs, hyp_b), "cer_kriti": cer(refs, hyp_k),
           "belbase_sec": sec_b, "examples": [{"said": r, "belbase": b, "kriti": k}
                                              for r, b, k in list(zip(refs, hyp_b, hyp_k))[:8]]}
    res["pass"] = abs(res["cer_belbase_init"] - res["cer_kriti"]) <= PARITY_TOLERANCE
    step("parity", **res)
    return res["pass"]


def main():
    install()
    base_dir, base_cfg, langs, ne_model = unpack()
    tok_en = english_tokenizer()
    tok_ne, n_ne = nepali_tokenizer_dir(ne_model)
    model = build(base_dir, base_cfg, langs, tok_ne, n_ne, tok_en)
    if parity(model):
        model.save_to(str(OUT / "belbase-init.nemo"))
        step("saved", file="belbase-init.nemo", mb=round((OUT / "belbase-init.nemo").stat().st_size / 1e6))
    else:
        step("not_saved", reason="parity failed: the surgery is wrong, see the parity step")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        step("error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-4000:])
        raise

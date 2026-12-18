"""Runs on Kaggle (GPU T4 x2, internet): is there free, paid-use-friendly Nepali speech that would actually improve Kriti?

Kriti's weak spots in Just Notes (lab/simulate): spoken numbers ("एक लाख बीस हजार" -> "१०२०००") and English words
inside Nepali. For each set this measures
  coverage   how many sentences hold spoken numbers / English words (the train part, all of it)
  headroom   Kriti's character error (the app's own decoder, just_notes/stt/kriti_onnx.py from GitHub) on up to
             SAMPLE clips with numbers or English ("target") and SAMPLE without ("other")
and applies the decision rules below, fixed before any result was seen.

Train Kriti on a set only if ALL hold:
  1. the license allows a paid product (CC0, CC BY, CC BY-SA)
  2. at least MIN_TARGET_UTTS sentences with numbers or English words
  3. Kriti's error on target clips >= HEADROOM_RATIO x its error on other clips, and >= MIN_TARGET_CER
  4. Kriti's error on other clips >= SEEN_CER (lower: Kriti has most likely learned from this set already)

Writes /kaggle/working/stt_data_check.json and a few examples of number errors.
"""

import csv
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path("/kaggle/working")
TMP = Path("/tmp/stt")
SAMPLE = 300
MIN_TARGET_UTTS = 2000
HEADROOM_RATIO = 1.5
MIN_TARGET_CER = 0.10
SEEN_CER = 0.05
SLR = ["https://openslr.trmal.net/resources", "https://www.openslr.org/resources"]
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np"
KRITI = "https://github.com/sahasbelbase/kriti/releases/download/onnx-v1"
KRITI_FILES = ("encoder.onnx", "decoder.onnx", "joint.onnx", "model_config.json", "tokens.json", "punctuation_head.json")
APP = "https://raw.githubusercontent.com/sahasbelbase/JustNotes/main/just_notes/stt/kriti_onnx.py"
csv.field_size_limit(1 << 30)

NE_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
NE_NUMBER_WORDS = set((
    "एक दुई तीन तिन चार पाँच पांच सात आठ नौ दश दस एघार बाह्र तेह्र चौध पन्ध्र सोह्र सत्र अठार उन्नाइस बीस बिस "
    "एक्काइस बाइस तेइस चौबीस चौबिस पच्चीस पच्चिस छब्बीस सत्ताइस अठ्ठाइस उनन्तीस तीस तिस चालीस चालिस पचास साठी "
    "सत्तरी असी नब्बे सय हजार लाख करोड अर्ब डेढ अढाई साढे पहिलो दोस्रो तेस्रो चौथो पाँचौँ गते प्रतिशत").split())
# English as it is usually written in Devanagari (loanwords), plus Latin letters
NE_ENGLISH_WORDS = set((
    "कम्प्युटर इन्टरनेट मोबाइल फोन अफिस मिटिङ मेसेज इमेल डाटा सफ्टवेयर प्रोजेक्ट रिपोर्ट टिम म्यानेजर बैंक बैङ्क "
    "क्लाइन्ट सपोर्ट अपडेट लगइन पासवर्ड वेबसाइट अनलाइन अनलाइन टेस्ट टेस्टिङ स्कूल कलेज युनिभर्सिटी डाक्टर "
    "होटल बस ट्याक्सी पार्टी प्लान बजेट सिस्टम सर्भर डिजाइन मार्केट मार्केटिङ सेल्स कम्पनी लाइसेन्स भिसा "
    "ल्यापटप प्रिन्टर फाइल ओके सरी थ्याङ्क्यु प्लिज").split())


def log(*a):
    print(*a, flush=True)


def fetch(urls, name=None) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    urls = [urls] if isinstance(urls, str) else urls
    dest = TMP / (name or urls[0].rsplit("/", 1)[1])
    if dest.exists():
        return dest
    for url in urls:
        try:
            log("download", url)
            subprocess.run(["wget", "-q", "-O", str(dest), url], check=True, timeout=3600)
            return dest
        except Exception as e:
            log("  failed:", e)
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {name or urls[0]}")


def words_of(text: str) -> list:
    t = unicodedata.normalize("NFC", text).translate(NE_DIGITS)
    return re.findall(r"[\u0900-\u0963\u0966-\u097F]+|[A-Za-z]+|\d+", t)


def kinds(text: str) -> tuple:
    w = words_of(text)
    numbers = any(x.isdigit() or x in NE_NUMBER_WORDS for x in w)
    english = any(re.fullmatch(r"[A-Za-z]+", x) or x in NE_ENGLISH_WORDS for x in w)
    return numbers, english


def chars(text: str) -> str:
    return "".join(words_of(text)).lower()


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def comfort_noise(a: np.ndarray) -> np.ndarray:  # same as just_notes/stt/kriti_engine.py
    if len(a) < 3200:
        return a
    frames = a[: len(a) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    loud = float(np.percentile(rms, 95))
    floor = loud * 10 ** (-30 / 20)
    if loud < 1e-4 or float(np.percentile(rms, 10)) >= floor:
        return a
    return a + (floor * np.random.default_rng(len(a)).standard_normal(len(a))).astype(np.float32)


def load_kriti():
    d = TMP / "kriti"
    d.mkdir(parents=True, exist_ok=True)
    for f in KRITI_FILES:
        if not (d / f).exists():
            urllib.request.urlretrieve(f"{KRITI}/{f}", d / f)
    src = TMP / "kriti_onnx.py"
    urllib.request.urlretrieve(APP, src)
    sys.path.insert(0, str(TMP))
    use_gpu()
    from kriti_onnx import KritiOnnx

    return KritiOnnx(d, quantized=False, threads=4)


GPU = {"provider": "CPU"}


def use_gpu() -> None:
    """Kaggle GPU (T4 x2): the encoder, Kriti's heavy part, runs on CUDA. The decoder and joint are run once per
    audio frame with tiny inputs, which is faster on the CPU than paying a GPU launch for each step."""
    try:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"], check=True)
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            log("no CUDA provider: CPU only", ort.get_available_providers())
            return
        original = ort.InferenceSession

        def session(path, sess_options=None, providers=None, **kw):
            if "encoder" in str(path):
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            s = original(path, sess_options, providers=providers, **kw)
            if "encoder" in str(path):
                GPU["provider"] = s.get_providers()[0]
                log("encoder runs on", s.get_providers())
            return s

        ort.InferenceSession = session
    except Exception as e:
        log("GPU setup failed, CPU only:", e)


def to16k(data: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(16000, sr)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    return audio


def headroom(kriti, clips: list, name: str) -> dict:
    """clips: [(text, audio bytes loader)]. Kriti's character error on target vs other clips."""
    rng = random.Random(0)
    target = [c for c in clips if any(kinds(c[0]))]
    other = [c for c in clips if not any(kinds(c[0]))]
    res, examples = {}, []
    for label, group in (("target", target), ("numbers", [c for c in target if kinds(c[0])[0]]),
                         ("english", [c for c in target if kinds(c[0])[1]]), ("other", other)):
        pick = rng.sample(group, min(SAMPLE, len(group)))
        errors = total = 0
        t0 = time.time()
        for text, get in pick:
            hyp = kriti.transcribe(comfort_noise(to16k(get())), danda=False)
            ref = chars(text)
            errors += edit_distance(ref, chars(hyp))
            total += len(ref)
            if label == "numbers" and len(examples) < 12:
                examples.append({"said": text, "kriti": hyp})
        res[label] = {"clips": len(pick), "cer": round(errors / max(1, total), 4), "sec": round(time.time() - t0)}
        log(name, label, res[label])
    return {**res, "number_examples": examples}


def coverage(texts: list, sec_per_utt: float) -> dict:
    k = [kinds(t) for t in texts]
    n = sum(1 for a, _ in k if a)
    e = sum(1 for _, b in k if b)
    t = sum(1 for a, b in k if a or b)
    return {"utterances": len(texts), "with_numbers": n, "with_english": e, "with_either": t,
            "est_hours_with_either": round(t * sec_per_utt / 3600, 1)}


def decide(cov: dict, head: dict, license_ok: bool) -> dict:
    tgt, oth = head["target"]["cer"], head["other"]["cer"]
    checks = {
        "1_license_allows_paid_use": license_ok,
        "2_enough_target_sentences": cov["with_either"] >= MIN_TARGET_UTTS,
        "3_kriti_weak_on_target": tgt >= HEADROOM_RATIO * oth and tgt >= MIN_TARGET_CER,
        "4_not_already_learned": oth >= SEEN_CER,
    }
    return {"checks": checks, "train_on_it": all(checks.values())}


def fleurs(kriti) -> dict:
    out = {"license": "CC BY 4.0"}
    rows = {}
    for split in ("train", "dev", "test"):
        rows[split] = list(csv.reader(open(fetch(f"{FLEURS}/{split}.tsv", f"fleurs_{split}.tsv"), encoding="utf-8"),
                                      delimiter="\t", quoting=csv.QUOTE_NONE))
    out["coverage_train"] = coverage([r[2] for r in rows["train"] if len(r) > 2], 11.5)
    text = {r[1]: r[2] for r in rows["test"] if len(r) > 2}  # file name -> raw transcription
    tar = tarfile.open(fetch(f"{FLEURS}/audio/test.tar.gz", "fleurs_test.tar.gz"))
    clips = []
    for m in tar:
        if m.name.endswith(".wav") and Path(m.name).name in text:
            data = tar.extractfile(m).read()
            clips.append((text[Path(m.name).name], lambda d=data: d))
    out["headroom_test"] = headroom(kriti, clips, "fleurs")
    out["decision"] = decide(out["coverage_train"], out["headroom_test"], True)
    return out


def slr54(kriti) -> dict:
    out = {"license": "CC BY-SA 4.0"}
    rows = list(csv.reader(open(fetch([f"{b}/54/utt_spk_text.tsv" for b in SLR], "slr54.tsv"), encoding="utf-8"),
                           delimiter="\t", quoting=csv.QUOTE_NONE))
    text = {r[0]: r[2] for r in rows if len(r) > 2}
    out["coverage_all"] = coverage(list(text.values()), 4.5)
    z = zipfile.ZipFile(fetch([f"{b}/54/asr_nepali_0.zip" for b in SLR], "slr54_0.zip"))
    clips = [(text[Path(n).stem], lambda n=n: z.read(n)) for n in z.namelist()
             if n.endswith((".flac", ".wav")) and Path(n).stem in text]
    out["headroom_zip0"] = headroom(kriti, clips, "slr54")
    out["decision"] = decide(out["coverage_all"], out["headroom_zip0"], True)
    return out


def slr43(kriti) -> dict:
    out = {"license": "CC BY-SA 4.0"}
    z = zipfile.ZipFile(fetch([f"{b}/43/ne_np_female.zip" for b in SLR], "slr43.zip"))
    index = [n for n in z.namelist() if n.endswith("line_index.tsv")]
    text = {}
    for line in z.read(index[0]).decode("utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            text[parts[0].strip()] = parts[-1].strip()
    out["coverage_all"] = coverage(list(text.values()), 5.0)
    clips = [(text[Path(n).stem], lambda n=n: z.read(n)) for n in z.namelist()
             if n.endswith(".wav") and Path(n).stem in text]
    out["headroom"] = headroom(kriti, clips, "slr43")
    out["decision"] = decide(out["coverage_all"], out["headroom"], True)
    return out


def main():
    kriti = load_kriti()
    res = {"runtime": GPU, "rules": {"MIN_TARGET_UTTS": MIN_TARGET_UTTS, "HEADROOM_RATIO": HEADROOM_RATIO,
                     "MIN_TARGET_CER": MIN_TARGET_CER, "SEEN_CER": SEEN_CER, "SAMPLE": SAMPLE}}
    for name, fn in (("fleurs", fleurs), ("slr54", slr54), ("slr43", slr43)):
        try:
            res[name] = fn(kriti)
        except Exception as e:  # one broken source should not lose the others
            res[name] = {"error": f"{type(e).__name__}: {e}"}
            log(name, "FAILED", e)
        (OUT / "stt_data_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: v.get("decision") if isinstance(v, dict) else None for k, v in res.items() if k != "rules"},
                   ensure_ascii=False))


if __name__ == "__main__":
    main()

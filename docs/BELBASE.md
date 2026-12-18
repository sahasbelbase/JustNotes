# Belbase: one speech model for Nepali, English and both mixed

Status: **in development** (2026-12-18). Nothing ships until it beats the current setup on the Belbase benchmark.

## What it is

Belbase is an on-device speech recognition model for the way people in Nepal talk: Nepali and English mixed in the
same sentence, written the way it was said, Nepali in Devanagari and English in English
("भोलि client meeting छ, presentation ready गर्नुपर्छ").

Today Just Notes runs two models and glue code on every stretch of speech: Kriti (Nepali) and Whisper (English), a
router that picks one, and a word merge that patches English words back in. Belbase replaces all of it with one
model, which should fix garbled English inside Nepali at the source and remove Whisper, about 90% of transcription
time today.

How to describe it, accurately:
> Belbase is a 120M-parameter Conformer speech model with an RNN-T and CTC decoder, fine-tuned from AI4Bharat's
> MIT-licensed Nepali IndicConformer (the base of Naamche Labs' Kriti). Its vocabulary keeps the 256 trained Nepali
> word pieces and adds English ones, so it starts with Kriti's Nepali accuracy and learns English and switching.

Credit AI4Bharat (MIT notice required) in the About page and model card. Quote speed and accuracy numbers only after
they are measured.

## Starting point

- Source: `ai4bharat/indicconformer_stt_ne_hybrid_ctc_rnnt_large`, revision
  `cd09ba7720f3b17d259f6bfd03e1463bc5ba517d`, MIT. Gated (auto-approved, accepted 2026-12-18 on SahasBelbase). Copy in
  the private Kaggle dataset `sahasbelbase/belbase-base-indicconformer-ne`.
- It is AI4Bharat's multilingual-head checkpoint and officially needs their NeMo fork. Layout (read 2026-12-18):
  - `encoder.*`: standard Conformer, 17 layers, d_model 512 (copied whole)
  - `decoder.prediction.embed.weight` (5633, 640): 22 languages x 256 pieces + blank (row 5632)
  - `decoder.prediction.dec_rnn.*`, `joint.pred.*`, `joint.enc.*`: shared (copied whole)
  - `joint.joint_net.2.<lang>.weight/bias` (257, 640): one head per language, 256 pieces + blank
  - `ctc_decoder.decoder_layers.0.*` (5633, 512, 1): all languages + blank
  - Nepali is the 14th language: its rows are 3328..3583 (`langs.index("ne") * 256`)

## Stages and gates

Each stage shows measured results before the next starts. All GPU work on Kaggle (T4 x2), never the laptop.

### 1. Surgery: Belbase-init (kaggle/belbase_surgery.py)
Standard NeMo `EncDecHybridRNNTCTCBPEModel` with an aggregate tokenizer (NeMo's own code-switching recipe):
ids 0..255 AI4Bharat's Nepali SentencePiece, ids 256..511 a new English SentencePiece (256 BPE pieces, LibriSpeech
dev-clean text), id 512 blank. Encoder and shared layers copied; for the vocabulary layers the Nepali slice and the
blank row copied; English rows new, with their output biases at -10 so the model cannot pick them before training.

**Gate:** on 150 held-out FLEURS Nepali test clips, Belbase-init CER within 0.5 points of Kriti's. Otherwise the
surgery is wrong and nothing is saved.

### 2. Data (a Kaggle notebook writing NeMo manifests to a private Kaggle dataset)
Only data whose license allows a paid product:

| Source | Use | License |
|---|---|---|
| SLR54 Google Nepali ASR (151 h) | keep Nepali | CC BY-SA 4.0 |
| FLEURS ne_np (14 h) | train/dev only, its test stays evaluation-only | CC BY 4.0 |
| IndicVoices Nepali (463 h) | more Nepali, if access is granted | CC BY 4.0, gated (request needed) |
| LibriSpeech train-clean-100 (100 h) | English | CC BY 4.0 |
| Spliced code-switching | Nepali and English recordings joined mid-utterance, text segments tagged ne/en | derived from the above |
| Consented app contributions | real mixed speech, the most valuable | the users' consent, redacted |

The data check (kaggle/stt_data_check.py) decides whether the Nepali sets add anything for Kriti's weak spots
(numbers, English words): if Kriti has already learned them, they are only used to keep Nepali from drifting, not
as a source of gains. Never train on the edge-tts voices in lab/simulate.

Text: NFC, Nepali as AI4Bharat's tokenizer expects; English lowercase without punctuation in v1 (LibriSpeech style,
so English output is lowercase until a cased source is added). Manifests use NeMo's code-switching format
(text as a list of `{"str": ..., "lang": "ne"|"en"}` segments).

### 3. Pilot (1 to 2 GPU hours)
Short fine-tune on a small slice to prove the training setup runs and the losses fall, English rows learn, and
Nepali CER on FLEURS dev does not get worse.

**Gate:** Nepali CER no worse than Belbase-init by more than 0.5 points; English WER on LibriSpeech dev-clean
falling.

### 4. Full training (budget within 30 GPU hours a week)
Kaggle sessions stop at 12 hours: save a checkpoint every epoch to the notebook output and resume from it.
Mixed batches (roughly Nepali 50%, English 30%, spliced 20%), fp16, encoder learning rate lower than the new layers.

### 5. Belbase benchmark and release gate
- Nepali: FLEURS ne test (held out), SLR54 held-out speakers
- English: LibriSpeech test-clean
- Mixed: the lab/simulate meetings (clean and room) and real consented mixed clips when they exist
- Product: lab/simulate/run.py and notes_check.py through the app

**Release only if Belbase v1 beats v0 (today's Kriti + Whisper) on mixed speech, is no worse than 0.5 points on
Nepali and English, and is faster.** Otherwise keep v0.

### 6. Into the app
- Export to ONNX (NeMo exports the encoder and decoder-joint), check output matches PyTorch, publish as a release
  like Kriti (hashes checked by the downloader).
- Decoder: `just_notes/stt/kriti_onnx.py` style greedy RNN-T over the 513-row vocabulary; ids 0..255 detokenize
  with the Nepali SentencePiece, 256..511 with the English one; segments tagged ne/en for the transcript.
- Remove the Whisper pass and the word merge for the "mixed" setting when Belbase is installed; keep v0 as the
  fallback. Danda head: retrain the 1,025-parameter head on Belbase's encoder or keep it off at first.
- Measure again on lab/simulate before switching the default.

## Risks
- Nepali drift while learning English: mixed batches, lower encoder learning rate, gate after every stage.
- Spliced data is not real code-switching (different speakers, no co-articulation): real consented clips matter
  most and decide the final release.
- Lowercase English in v1.
- Kaggle limits (12 h sessions, 30 GPU h a week, 20 GB output): checkpoints, prepared data as private datasets.

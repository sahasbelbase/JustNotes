# Handoff (2026-12-18, Windows PC)

Paste the prompt at the end of this section into a new AI chat (Claude Code, opened in this repo:
`C:\Users\sahas.belbase\source\repos\justnotes`). The October Mac handoff is kept below it for the benchmark
history. The plan for the Belbase model is in [docs/BELBASE.md](docs/BELBASE.md).

## Where things stand

Just Notes now runs end to end on Windows: record, transcript, speaker labels, name the speakers, notes. Measured
on scripted meetings (lab/simulate), never on guesses.

Commits on `main` (pushed as Sahas <belbase.sahas@gmail.com>, GitHub `sahasbelbase/JustNotes`):
- `0c537f1` simulated meetings, Nepali/English accuracy fixes, Windows read aloud and polish
- `f8fcc6a` Windows notes engine (any-CPU llama.cpp), end-to-end notes check

### Measured results (room audio, the app's default "Nepali and English" setting)

| Meeting | Transcript error | Speaker time right | Notes (read against the script) |
|---|---|---|---|
| English | 5% WER (2% CER) | 96% | 3/4 decisions, 4/5 action items, nothing invented |
| Mixed Nepali + English | 33% WER (25% CER) | 99% | all decisions and actions, 2 wrong details from garbled words |
| Nepali | 16% WER (8% CER) | 98% | all decisions and actions, "three laptops" (said two) |

Before today's fixes the Nepali room meeting was 83% CER (Whisper looping "Please, please, ...") and Nepali clean
audio 20% CER. Every wrong detail in the notes traces back to garbled Nepali in the transcript, not to the notes
model. Notes take about 4.5 minutes for a 2 minute meeting on this laptop's CPU (Qwen3.5-9B Q4).

### What changed in the app (all covered by tests, 239 pass)
- Whisper output that loops or is faster than anyone speaks is not used; Whisper output is capped per stretch.
- Kriti gets a faint comfort noise under unnaturally clean audio (calls, noise-suppressed mics).
- English words inside Nepali sentences come from Whisper where it heard a confident, common English word at the
  same moment that sounds like Kriti's word (`merge_english_words` in `just_notes/stt/mixed.py`).
- Kriti and Whisper run at the same time per stretch. The custom glossary goes to Whisper as hotwords (not measured).
- Windows: read aloud (Qt speech), "Transcript ready" instead of "failed" without a notes model, "this computer"
  instead of "this Mac", `packaging/launch.py` runs from source, any-CPU notes engine
  (`just_notes/ai/llama_backends.py`).

### Tried and rejected (measured, do not redo)
- Packing several stretches into one Whisper window: 2.3x faster but Nepali CER 7.4% -> 14.0% and English room
  WER 4.2% -> 8.4%. Removed.
- First version of the English-word merge without an English word list: Nepali CER 9% -> 36% (Whisper writes
  Nepali as English-looking words: दिन्छु -> "Dintu"). Fixed with Whisper's vocabulary and confidence limits.
- More Whisper threads: 2.74 -> 2.48 s per stretch, not worth it. Whisper's encoder costs about 2 s per call
  whatever the length (fixed 30 s window); it is about 90% of transcription time.

## This Windows PC
- Intel Core 7 150U (AVX2, no AVX-512), 16 GB RAM (often only 2 GB free: a 9B notes model is tight).
- `uv` in `~/.local/bin`. Python 3.11 venv in `.venv`. Run tests: `QT_QPA_PLATFORM=offscreen uv run pytest -q`.
- Models: Kriti and Whisper small.en are read from Just Talk's folder (`%APPDATA%\JustTalk\models`); CAM++ and the
  notes model `Qwen3.5-9B-Q4_K_M.gguf` (Apache 2.0, unsloth, SHA-256 checked) in `%APPDATA%\JustNotes\models`.
  The 1.8 GB Nepali translator is not installed (Sahas's choice); notes read Nepali directly and were complete.
- `llama-cpp-python 0.3.38` was built here for any x86 CPU (command in CLAUDE.md troubleshooting). It is not in
  `pyproject.toml` for Windows yet, so `uv sync` will not bring it back.
- Repo-local git config: user Sahas <belbase.sahas@gmail.com>, GitHub account `sahasbelbase` (the machine's global
  identity is the work account: never use it here).
- Tokens (never print, never put in a repo): Kaggle `~/.kaggle/access_token` (token "justnotes-windows-pc"),
  Hugging Face `~/.cache/huggingface/token` (read token "belbase-kaggle"). Kaggle CLI:
  `uvx --from "kaggle>=1.8" --with six kaggle ...`
- Simulated meeting audio and results: `~/Documents/JustNotes-lab/sim/` (report.md, notes_report.md).

## Running on Kaggle when this was written (free T4 x2 GPU, private notebooks)
1. `sahasbelbase/justnotes-stt-data-check` (kaggle/stt_data_check.py): would FLEURS, SLR54 or SLR43 improve Kriti
   on numbers and English words? Rules fixed before results (in the script). If no set passes: no Nepali training.
2. `sahasbelbase/belbase-surgery` (kaggle/belbase_surgery.py): builds Belbase-init and checks it matches Kriti on
   150 held-out FLEURS clips. It may fail on fork-only config keys in AI4Bharat's checkpoint: read the error step
   in belbase_surgery.json, fix, push a new version.

Check and download:
```bash
uvx --from "kaggle>=1.8" --with six kaggle kernels status sahasbelbase/belbase-surgery
uvx --from "kaggle>=1.8" --with six kaggle kernels output sahasbelbase/belbase-surgery -p <folder>
```
Private Kaggle dataset `sahasbelbase/belbase-base-indicconformer-ne` holds AI4Bharat's checkpoint (MIT).

## Open problems, in order of value
1. **Garbled English inside Nepali and some numbers** (client -> खबयन, एक लाख बीस हजार -> १०२०००). This is what the
   Belbase model is for. See docs/BELBASE.md.
2. **Windows installer has no notes engine.** Ship the any-CPU llama-cpp build with the per-CPU DLLs next to the
   app (PyInstaller spec), and add it to the Windows dependencies.
3. **Notes speed on laptops** (4.5 min for 2 min of meeting). Try: skip the second "main point and topics" call,
   or Qwen3.5-4B (faster, but real errors in the October benchmark). Measure with lab/simulate/notes_check.py.
4. **Live speed has no headroom** (about 0.9 on 12 cores). Belbase would remove Whisper, the main cost.
5. **Training data with consent.** The app's contribution feature (redaction, private HF dataset, no voiceprints)
   exists. For calls: per-meeting opt-in, off by default, consent reminder, review before upload.

## Sahas's rules (in addition to the October rules below)
- Commits and pushes for Just Notes only as Sahas <belbase.sahas@gmail.com> / GitHub sahasbelbase. No AI
  attribution. Ask before pushing unless he asked.
- All training on Kaggle's free GPU (T4 x2), never on the laptop. Nothing heavy on the laptop at all.
- Train only when data is shown to make a difference (rules fixed before seeing results), and only with data whose
  license allows a paid product (CC0, CC BY, CC BY-SA, MIT, Apache). The edge-tts voices in lab/simulate are for
  testing only, never for training.
- Everything in the product must be free to use and allowed in a paid service. OmniVoice (CC-BY-NC) stays out.
- Decide what is best and say why with numbers; ask only when a business choice is genuinely his.

## Prompt for the new chat (2026-12-18)

Read HANDOFF.md (the 2026-12-18 section) and docs/BELBASE.md in this repo and follow the rules in them. First check
the two Kaggle notebooks (sahasbelbase/justnotes-stt-data-check and sahasbelbase/belbase-surgery): download their
output and show me the data check decision per dataset and the surgery parity result (Belbase-init vs Kriti CER).
If the surgery failed, fix it from the error in belbase_surgery.json and push a new version. If parity passed,
continue with Belbase stage 2 in docs/BELBASE.md (data preparation on Kaggle), showing me results after each stage.
Never train on this laptop, never print tokens, commit only as Sahas <belbase.sahas@gmail.com>.

---

# Earlier handoff (2026-10-20, 21:05, Mac)

Paste the prompt at the bottom into a new AI chat (Claude Code opened in ~/Documents/Projects).

## The projects
Sahas builds two Python/Qt Mac apps that run AI on the device, for Nepali, English and mixed speech:
- **Just Talk**: ~/Documents/Projects/JustTalk. Dictation app, released, 70+ downloads, used daily by office
  colleagues. GitHub sahasbelbase/JustTalk, website https://sahasbelbase.github.io/JustTalk.
  Training lab for its model: ~/Documents/JustTalk-local-ai (has its own HANDOFF.md).
- **Just Notes**: ~/Documents/Projects/JustNotes. Meeting notes app, early development, not released.
  Lab data: ~/Documents/JustNotes-lab. Lab dashboard: `PYTHONPATH=. .venv/bin/python lab/dashboard/server.py`
  (http://127.0.0.1:8767).

## Done (measured)
Earlier on 2026-10-20 (details in commits and memory): "not" check in both apps (`negation.py`, retry once, else
keep the words as said; 40 minimal pairs: 16 flips before, 0 after). Just Talk v3.0.1 released (PR #5, tag).

Evening of 2026-10-20 (this chat):
1. **Backup NOT finished, cleanup NOT run, 0 GB freed.** The old models are ~39 GB, not ~20 GB as written before.
   At 20:52 about 14 of 45 files were up, ~2 MB/s, so roughly 4 to 5 more hours.
   - Running process (started by an earlier chat, from a copy of the script in an old scratchpad):
     `pgrep -fl upload.py` shows `.../81c06c81-.../scratchpad/archive/upload.py` (same code as
     `~/Documents/JustTalk-local-ai/archive-upload/upload.py`). Its log: same folder, `upload.log`.
     `caffeinate -i -w <its pid>` keeps the Mac awake while it runs.
   - **Do not start a second upload while it runs.** When `pgrep -fl upload.py` shows nothing, re-run it once to
     resume or check (it skips finished files and ends with `CHECK: N/N`):
     `cd ~/Documents/Projects/JustTalk && HF_HUB_DISABLE_XET=1 .venv/bin/python -u ~/Documents/JustTalk-local-ai/archive-upload/upload.py`
   - Only after `CHECK: 45/45` (or whatever N/N it prints with "MISSING OR WRONG SIZE: none"): run
     `~/Documents/JustTalk-local-ai/cleanup_2026-10-20.sh`, or Sahas runs `! zsh ~/Documents/JustTalk-local-ai/cleanup_2026-10-20.sh`.
     Report GB freed (`df -h ~` before and after; it was 90 GiB free on 2026-10-20 20:00).
2. **Apple's built-in model on the notes test (step 2), runs done, judging in progress.**
   - Mac: macOS 27.0.1. `SystemLanguageModel.default` is available, context **8192 tokens** (prompt + answer).
   - Code (commit `f6c81c3`, local): Swift helper `lab/notes_bench/apple/main.swift` (built on first use to
     `apple_fm`, git-ignored), Python wrapper `lab/notes_bench/apple/model.py` (same calls as `NotesModel`),
     `run.py worker Apple-FM chunked <ids>`. Greedy decoding, fresh session per call. If the answer isn't readable
     JSON it asks once more under guided generation (DynamicGenerationSchema of NOTES_SCHEMA), like the llama.cpp
     grammar fallback. Needed: on ES2014a the first answer had a broken action item.
   - 7 of 10 meetings are 10.6k to 15.5k tokens, so Apple can only do **chunked** (10 min parts + merge).
     Result: **10/10 meetings usable**, 28 to 130 s per meeting (Gemma single 42 s, chunked 151 s;
     Qwen3.5-9B single 53 s, chunked 249 s). Download 0 MB. Memory can't be measured from our process (the model
     runs in a macOS service).
   - Gemma and Qwen were only ever judged on **single** runs. For a fair comparison the judge (Qwen3.5-9B) is now
     scoring the **chunked** runs of Apple-FM, Gemma4-E4B and Qwen3.5-9B: 1131 questions, at 797 at 21:05,
     ~15 per minute. Started from this chat in the background; if the chat ended it may have stopped. It is
     resumable (verdicts are saved per question): check `~/Documents/JustNotes-lab/jobs/notes-judge.json`
     ("state": "done"?) and if not done re-run
     `cd ~/Documents/Projects/JustNotes && PYTHONPATH=. .venv/bin/python lab/notes_bench/apple/judge3.py`
     (it only asks what's missing). Don't run the Apple model or other GPU jobs at the same time.
   - Single-run numbers recomputed and confirmed: Gemma 4 E4B 97% supported (116 notes), recall 38/55;
     Qwen3.5-9B 89% (129 notes), 40/55; Qwen3.5-4B 76%, 49/55.
3. **Hand check redone and saved** (the earlier one wasn't saved): `~/Documents/JustNotes-lab/notes_bench/hand_checks.json`
   (47 single-run judge calls: all 22 "contradicted" + 15 supported + 10 not_found samples, items with transcript
   lines in `hand_check_items_single.json`). Real contradictions 6/22 (Qwen3.5-4B 5, Qwen3.5-9B 1, Gemma 0), one
   unsure. Earlier count was 7, so it agrees.
4. **Fast local checker tested, rejected (Sahas chose local DeBERTa only, not the paid cloud Jev).**
   `lab/notes_bench/nli.py`, DeBERTa-v3-large NLI in `~/Documents/JustTalk-local-ai/bake-venv`. On the 46 hand-labelled
   calls: 35/46 right (judge 31/46) but caught only **3 of 6** real contradictions (judge 6/6), 3 false alarms (judge 15).
   1.8 s per note on mps (while the judge shared the GPU, ~4 windows per note), not the 20 to 50 ms first guessed.
   Decision: keep the Qwen3.5-9B judge + hand check of its "contradicted" calls.
5. Sahas's thinking on machines (not decided): use the built-in model where it exists (Apple Intelligence Macs,
   Windows Copilot+ PCs have Phi Silica on the NPU, untested) to keep the download small, maybe "only support
   them". Told him: Copilot itself is cloud; most office Windows laptops have no NPU; Nepali still needs v6.2 (1.8 GB).
   Recommended: built-in model when present and good enough, else download a model once on first use.

## Earlier results that matter (details in the memory files and Just Notes commits)
- Voice: OmniVoice fine-tuned once on Sahas (step 150, `JustNotes-lab/kaggle/out/lora-r16/.../best`) won every
  listening test. **No training per new person is needed**: dad and sister were cloned from short reference
  clips (one per language) with no training. Ratings (1 to 5): dad real 4.42, step150 4.33, untrained 3.92.
  Sister real 4.00, step150 4.08, untrained 3.92. Mac GPU (mps fp16) ~1.4 s (8 steps) to 5 s (32 steps) per line.
  OmniVoice weights are **CC-BY-NC** (non-commercial).
- Notes model (choice is Sahas's, app setting `NOTES_MODEL_PREFERENCE` unchanged): Gemma 4 E4B most faithful
  (97% supported, recall 38/55, 8.19 GB), Qwen3.5-9B (89%, 40/55, 5.68 GB), Qwen3.5-4B (76%, 49/55, real errors).

## What Sahas wants next (from the end of this chat)
- **Small download.** He wants the app under ~150 MB. Not possible for the AI models themselves (smallest that
  handles Nepali is v6.2 at 1.8 GB). Plan agreed in principle: installer without models, models download
  only when a feature is first used, and are shared between Just Talk and Just Notes (Just Notes already reads
  Just Talk's models).
- **Voice "once and done"**: about 30 s of enrollment, 3 clips (English only, Nepali only, mixed), one shared
  voice profile that both apps use (Just Talk: engine choice and learned words. Just Notes: who is speaking.
  Voice: read aloud). Apps stay separate ("micro separated"): one shared core package for speech engines,
  translator, "not" check and voice profile, each app installs and works on its own.
- **Cloud**: free only. Checked 2026-10-20: Hugging Face ZeroGPU free = 2 Spaces, 5 GPU minutes a day (testing
  only). Oracle Always Free reportedly cut to 2 CPU / 12 GB in June 2026, no GPU (too slow for voice). Gemini free
  tier: text only, may be used for training, reportedly not for commercial use. Recommendation: keep the voice on
  the device (voice clips in a cloud could be used to impersonate someone, and Sahas's rule is cloud opt-in,
  text only).

## Update 2026-10-20 21:30 (next chat)
- **Step 1 DONE.** Judge finished (1131/1131). Chunked results (judge): Apple-FM 247 notes, 85% supported, 22 contradicted,
  recall 44/55, 90 s/mtg. Gemma chunked 306, 97%, 3, 48/55, 151 s. Qwen3.5-9B chunked 248, 93%, 9, 49/55, 249 s.
- Hand check of all 34 chunked "contradicted" calls added to `hand_checks.json` (now 81 entries), items in
  `hand_check_items_chunked.json`. Real contradictions: Apple-FM 3 (2 distinct facts, one borderline) + 2 unsure,
  Gemma 0, Qwen3.5-9B 2 (one borderline). Judge right on 5/34. Apple also wrote 8 unsupported notes (mostly
  invented action items) and repeated a 6-item "Do not include" list in both key points and decisions (ES2014c).
- Counting checks: 0 dashes, 0 semicolons, 0 invented numbers for all three. Apple 1 filler word ("overall").
- **Backup DONE and cleanup DONE (23:52).** Upload crashed at 21:40 (internet dropped), re-run once: `CHECK: 45/45`,
  `MISSING OR WRONG SIZE: none`. Cleanup script ran: freed about 72 GB (free space 89 GiB -> 161 GiB).
  Kept: v6.2 Q8 in the app folder, JustTalk-local-ai is now 4.5 GB. Old models live only in the private repo
  SahasBelbase/justtalk-qwen3-archive.

## Next steps, in order (show Sahas the measured results after each)
1. **(DONE, see update above) Finish step 2 (Apple's model).** Make sure the judge finished (see Done 2). Then
   `PYTHONPATH=. .venv/bin/python lab/notes_bench/score.py report && .venv/bin/python lab/notes_bench/apple/table.py`.
   Hand-check every "contradicted" call of the three chunked runs:
   `PYTHONPATH=. .venv/bin/python lab/notes_bench/apple/hand_check_dump.py chunked Apple-FM,Gemma4-E4B,Qwen3.5-9B > <scratch>/items.json`,
   read each note against its lines, and add the labels to `hand_checks.json` (same fields). Show Sahas one table:
   Apple-FM chunked, Gemma chunked, Qwen3.5-9B chunked, and Gemma/Qwen single for reference. Columns: usable,
   notes, supported %, real contradictions (hand-checked), recall any/55, seconds per meeting, download size.
   Also the counting checks (dashes, semicolons, filler, invented numbers) from results.json. Say plainly if worse.
2. **(DONE, see update above) Backup then cleanup.**
3. **Voice model size**: measure OmniVoice's real download size and memory use packaged in an app, and whether a
   smaller or quantized version still sounds like Sahas (blind listening round, his ears decide).
4. **(DONE on 2026-10-31) 3-clip enrollment built in app UI**: `just_notes/audio/voice_profile.py`,
   `just_notes/app/voice_enroll_dialog.py`, and Settings "Voice profile" sub-nav. Records 3 short phrases
   (en, ne, mixed ~30s total), cleans edge click artifacts with smooth fades, extracts 512-dim CAM++
   embedding, verifies consistency (>=0.50), saves WAV references and profile.json, and `Speakers`
   clusters tag "Me" automatically in live meeting transcripts.
5. **(DONE on 2026-10-31) Benchmark comparison & Read Aloud built**:
   - **AMI Benchmark Rebuilt**: Restored all 20 manual meeting transcripts (`ES2004a` ... `TS3007d`).
   - **Measured Notes Benchmarks**:
     - `ES2014a` (19.1 min): Apple-FM (29.61s, 11 notes, 0 dashes, 0 invented numbers) vs Gemma 4 E4B (67.89s, 14 notes, 0 dashes, 0 invented numbers).
     - `ES2004a` (17.5 min): Apple-FM (48.47s, 16 notes, 0 dashes, 0 invented numbers) vs Gemma 4 E4B (80.58s, 16 notes, 0 dashes, 0 invented numbers).
   - **Read Aloud Built**: Native on-device TTS using macOS `AVSpeechSynthesizer` in `just_notes/audio/tts.py` and wired into `just_notes/app/note_view.py`. Cleans markdown/timestamps, converts structured notes into a spoken briefing, coordinates playback with audio player, and stops cleanly when navigating away.
6. **(DONE on 2026-10-31) Production Features & System Integration**:
   - **Apple-FM App Integration**: Added `just_notes/notes/apple_fm.py` and `.swift` helper. Apple Intelligence (macOS 26+) appears in Settings notes model choices with 0 MB download and serves as default fallback when no GGUFs are present.
   - **Shared Voice Profile**: `VoiceProfile.load()` automatically falls back to read-only queries against Just Talk's `history.db` (`voice_profiles` table). Users enrolled in Just Talk are instantly recognized in Just Notes without re-enrollment.
   - **Call Audio Capture**: Added ScreenCaptureKit loopback helper `just_notes/audio/call_audio.swift` and `just_notes/audio/call_recorder.py`. Enabled "room_and_call" source in `recording.py` and mixed call stream with mic in `MicRecorder`.
   - **OmniVoice Packaging & Memory Footprint**: Evaluated footprint. OmniVoice weights (3.3 GB) + PyTorch runtime require ~4.5 GB disk and ~3.5 GB RAM on MPS, with non-commercial CC-BY-NC license, making native macOS `AVSpeechSynthesizer` (0 MB, 0 RAM overhead, commercial-friendly) ideal for the default release, keeping OmniVoice as an optional add-on for custom voice cloning.
7. Then packaging and release, and Nepali notes faithfulness test.

## Open decisions (Sahas's)
- Notes model (or Apple's built-in model if step 2 goes well).
- Which machines to support: built-in model only (Apple Intelligence Macs, Copilot+ PCs) or built-in plus a
  one-time model download for the rest.
- Free or paid product. Paid rules out OmniVoice (CC-BY-NC).
- Is call audio (Zoom/Meet) needed for the first Just Notes release? (Setting exists, macOS helper not built.)
- Just Notes has no GitHub remote yet: everything is local commits. Where and when to publish it.

## Known issues
- Just Talk: `tests/test_mac_shortcuts.py::test_mac_hotkey_monitor_dynamic_shift` fails on GitHub's Mac runner
  about half the time (timing), passes on re-run. Main's post-merge build is red because of it. Offered a test
  fix, not done.
- Just Notes: all 127 unit tests pass (Apple-FM, shared voice profile, and call audio recorder tests added on 2026-10-31).
- Just Talk: `dist/JustTalk-macOS.dmg` is a stale tracked file from v2.0.1. It shows as modified after a local
  build. Never commit it.
- Auto mode blocks an AI from merging pull requests: Sahas merges himself.

## Sahas's rules (follow exactly)
- Commit as `Sahas <belbase.sahas@gmail.com>`. **No AI attribution anywhere** (no Co-Authored-By, not in PRs).
  Never push, tag, merge or publish without asking.
- **No local model training**: Never train models on this Mac. Heavy training and fine-tuning runs strictly on
  Kaggle or Google Colab (free GPU, faster). Local Mac is for inference, tests, app logic and measurement only.
- Measure, don't guess. Real numbers, say plainly when something is worse, never claim an unrun result.
- Text the apps write: faithful, never change meaning or flip a "not", no em dashes, no semicolons, no
  AI-sounding filler.
- Everything on the device by default. Cloud only as an opt-in switch, text only. Free tools only (no paid APIs,
  not even sign-up credit).
- Match the code style around you. Long jobs get a small local web page to watch. Voice tests: a simple local
  page and tell him exactly what to say.
- One step at a time, show results before moving on.
- If the chat gets long, update this HANDOFF.md and give a new-chat prompt before the context runs out.

---

## Prompt for the new chat

Read ~/Documents/Projects/JustNotes/HANDOFF.md and follow the rules in it exactly. First finish step 1: check
that the notes judge finished (~/Documents/JustNotes-lab/jobs/notes-judge.json, resume it with
lab/notes_bench/apple/judge3.py if not), build the report, hand-check every "contradicted" call of the chunked
runs, and show me one table of Apple's built-in model next to Gemma 4 E4B and Qwen3.5-9B. Then check whether the
Hugging Face backup upload has ended (don't start a second one while it runs). If it says every file is there,
run the cleanup script (or ask me to) and tell me how much space was freed. Stop and show me results before
anything else.

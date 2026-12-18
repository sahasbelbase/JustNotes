# CLAUDE.md — Setup, Architecture, and Troubleshooting Guide for Just Notes

This file gives an AI coding assistant (or developer) everything needed to install, verify, run, test, and build **Just Notes** on **macOS** and **Windows**.

---

## 1. Quick Automated Setup

Run the setup script for your OS from the repository root:

- **macOS:**
  ```bash
  bash scripts/setup_mac.sh
  ```
  (Pass `--with-local-ai` to also download the 1.8 GB `justtalk-qwen3-1.7b-v6.2-Q8_0.gguf` offline Nepali→English translator; pass `--skip-models` if models are already present or you only want to run tests.)

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
  ```
  (Pass `-WithLocalAI` to also download the local Qwen GGUF model, or `-SkipModels` to skip model downloads.)

Both scripts install dependencies, download missing speech/speaker models, check imports, and run `uv run pytest -q` to verify the installation.

---

## 2. Requirements & Python Version

- **Python:** `3.11` (pinned in `.python-version`, `requires-python = ">=3.11"` in `pyproject.toml`)
- **Package manager:** [`uv`](https://docs.astral.sh/uv/) (recommended; manages `.venv` and `uv.lock`)
- **macOS extras:** Xcode Command Line Tools (`swiftc`) for building `apple_fm` and `call_audio` helpers (`xcode-select --install`)

### Core Dependencies (`pyproject.toml`)
- Runtime: `pyside6`, `numpy`, `scipy`, `onnxruntime`, `sounddevice`, `httpx`
- macOS-only runtime: `llama-cpp-python`, `pyobjc-core`, `pyobjc-framework-avfoundation`, `pyobjc-framework-cocoa`, `pyobjc-framework-speech`
- Dev / Test / Lab (installed by default via `uv sync`): `pytest`, `pyinstaller`, `faster-whisper`

---

## 3. Manual Setup Steps

### macOS
```bash
# 1. Install uv if missing
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install Python 3.11 and sync dependencies
uv python install 3.11
uv sync

# 3. Verify tests pass
uv run pytest -q
```

### Windows
```powershell
# 1. Install uv if missing
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Install Python 3.11 and sync dependencies
uv python install 3.11
uv sync

# Optional: install llama-cpp-python if running local GGUF models on Windows
uv pip install llama-cpp-python

# 3. Verify tests pass
uv run pytest -q
```

---

## 4. Model Downloads & Paths

Just Notes looks for models in its own data directory first, and falls back (read-only) to Just Talk's models directory if installed (`just_notes/paths.py`):

- **macOS:** `~/Library/Application Support/JustNotes/models/` (fallback: `~/Library/Application Support/JustTalk/models/`)
- **Windows:** `%APPDATA%\JustNotes\models\` (fallback: `%APPDATA%\JustTalk\models\`)

| Model | Purpose | Relative Path | Source URL |
|---|---|---|---|
| **Kriti (`onnx-v1`)** | Offline Nepali STT (~475 MB) | `kriti-onnx-v1/` (`encoder.onnx`, `decoder.onnx`, `joint.onnx`, `model_config.json`, `tokens.json`, `punctuation_head.json`) | `https://github.com/sahasbelbase/kriti/releases/download/onnx-v1/<filename>` |
| **WeSpeaker CAM++** | Speaker embeddings / diarization (~28 MB) | `wespeaker/voxceleb_CAM++.onnx` | `https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx` |
| **JustTalk Qwen3 1.7B v6.2** | Offline Nepali→English translation (~1.8 GB) | `local-ai/justtalk-qwen3-1.7b-v6.2-Q8_0.gguf` | `https://huggingface.co/SahasBelbase/justtalk-qwen3-gguf/resolve/main/justtalk-qwen3-1.7b-v6.2-Q8_0.gguf` |
| **Notes GGUF (optional)** | Offline note writing (if not using Apple Intelligence or Cloud LLM) | `local-ai/gemma-4-E4B-it-Q8_0.gguf` (or `Qwen3.5-9B-Q4_K_M.gguf`, `Qwen3.5-4B-Q8_0.gguf`) | HuggingFace GGUF |
| **Whisper `small.en` (optional)** | English STT when Apple Speech isn't available (source runs / Windows) | `small.en/` | `Systran/faster-whisper-small.en` |

---

## 5. Running, Testing, and Building

### Run the Desktop App from Source
```bash
uv run python packaging/launch.py
```

### Run the Test Suite
```bash
uv run pytest -q
```

### Compare Transcript & Notes on a Recorded Meeting
```bash
uv run python scripts/test_meeting.py --list
uv run python scripts/test_meeting.py 1 --saved-only
uv run python scripts/test_meeting.py 1 --local
uv run python scripts/test_meeting.py 1 --cloud --glossary "Wispr Flow, Graph API"
```

### Build Packaged App
- **macOS (`.app` + `.dmg`):**
  ```bash
  bash packaging/mac/build_app.sh
  xattr -cr "dist/Just Notes.app"
  open "dist/Just Notes.app"
  ```
- **Windows (`.exe`):**
  ```powershell
  uv run pyinstaller --clean -y --distpath dist --workpath build/pyinstaller packaging/justnotes.spec
  ```

---

## 6. Key Files Map

- `just_notes/audio/source.py` — `AudioSource` protocol and `AudioChunk(samples, start, speaker)`
- `just_notes/recorder.py` — `MicSource` and `MicRecorder`
- `just_notes/audio/call_recorder.py` — `SystemAudioSource` / `CallAudioRecorder` (`ScreenCaptureKit` on macOS)
- `just_notes/live.py` — `LiveTranscriber`, `Speakers` (CAM++), `turns()`
- `just_notes/stt/mixed.py` — Mixed Nepali + English dual-engine router (Kriti + Apple Speech / Whisper)
- `just_notes/notes/summarize.py` — Notes prompts, normalization, glossary injection, Markdown export
- `just_notes/notes/cloud.py` — `OpenAINotesModel` (OpenAI-compatible client, whole-transcript summarization)
- `just_notes/pipeline.py` — Post-recording pipeline, Cloud LLM + local Qwen offline fallback
- `just_notes/settings.py` — `Settings` JSON + `0600` owner-only `cloud_api_key` storage
- `just_notes/store.py` — SQLite + FTS5 trigram search store (`notes.sqlite`)
- `just_notes/app/` — PySide6 UI (`window.py`, `recording.py`, `note_view.py`, `settings_view.py`)

---

## 7. Troubleshooting Common Errors

- **macOS blocks opening `dist/Just Notes.app` ("damaged" or "unidentified developer"):**
  Run `xattr -cr "dist/Just Notes.app"` and re-open it.
- **Apple Speech hangs or prints `"Apple speech isn't allowed for this process: using Whisper for English"`:**
  macOS only grants Speech Recognition permission to the signed `.app` bundle launched via Finder/`open` (not when running `python` directly from Terminal). When running from source, Just Notes automatically uses `faster-whisper` (`small.en`) if present.
- **`Kriti, the Nepali speech engine, isn't on this Mac`:**
  Ensure all 6 files exist inside `models/kriti-onnx-v1/` (see Section 4). Re-run `scripts/setup_mac.sh` or `scripts/setup_windows.ps1`.
- **`sounddevice` / PortAudio error or no microphone detected:**
  - macOS: Check **System Settings → Privacy & Security → Microphone** for Terminal / Just Notes.
  - Windows: Ensure a default recording device is enabled in Sound Settings and Microsoft Visual C++ Redistributable is installed.
- **`llama-cpp-python` fails to install or load on Windows:**
  `llama-cpp-python` is optional on Windows (needed only for local `.gguf` models). Install a prebuilt CPU/CUDA wheel (`uv pip install llama-cpp-python`) or enable Cloud LLM in Settings.
- **Notes fail on Windows with `Windows Error 0xc000001d` (illegal instruction), or "no backends are loaded":**
  The ready-made Windows `llama-cpp-python` wheel assumes AVX-512, which most laptops lack. Build it for any x86 CPU
  (needs Visual Studio C++ Build Tools; about 11 minutes):
  ```powershell
  $env:CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON"
  uv pip install --python .venv "llama-cpp-python==0.3.38" --no-binary llama-cpp-python --reinstall-package llama-cpp-python --no-cache
  ```
  `just_notes/ai/llama_backends.py` then loads the right per-CPU library (`site-packages/bin/ggml-cpu-*.dll`).
- **Cloud LLM fails with HTTP 401/404 or timeout:**
  Verify `API base URL` (should end in `/v1`, e.g. `https://api.openai.com/v1`), `Model name`, and `API key` in **Settings → Note writing**. Just Notes automatically falls back to local Qwen + on-device notes if a local model is installed.
- **PySide6 / Qt fails to start on headless CI/Linux:**
  Run tests with `QT_QPA_PLATFORM=offscreen uv run pytest -q`.

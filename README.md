# Just Notes

Local-first meeting and voice notes in **Nepali**, **English**, or a mix of both. Record audio, get a speaker-labeled transcript, generate structured English notes (summary, decisions, action items with owner and deadline, open questions), copy or export as Markdown (`.md`), and optionally connect a local-only MCP server for Claude.

---

## Installing Everything Just Notes Needs

### 1. Python & Package Manager (`uv`)
Just Notes requires **Python 3.11+** (pinned to `3.11` in `.python-version`).

Install `uv`:
- **macOS:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Install Python 3.11 and all dependencies in one command:
```bash
uv python install 3.11
uv sync
```

### 2. Dependencies (from `pyproject.toml`)
`uv sync` installs every package below automatically. If installing manually with `pip` or `uv pip install`:

| Package | Purpose | Exact Install Command |
|---|---|---|
| `pyside6>=6.11.2` | Desktop UI | `uv pip install "pyside6>=6.11.2"` |
| `numpy>=2.4.6` | Audio buffers & DSP | `uv pip install "numpy>=2.4.6"` |
| `scipy>=1.17.1` | Signal processing | `uv pip install "scipy>=1.17.1"` |
| `onnxruntime>=1.30.0` | Kriti STT & CAM++ speaker inference | `uv pip install "onnxruntime>=1.30.0"` |
| `sounddevice>=0.5.6` | Microphone capture (PortAudio) | `uv pip install "sounddevice>=0.5.6"` |
| `httpx>=0.28.1` | Model downloads & HTTP | `uv pip install "httpx>=0.28.1"` |
| `llama-cpp-python>=0.3.36` | On-device GGUF Qwen/Gemma inference (macOS default; optional on Windows) | `uv pip install "llama-cpp-python>=0.3.36"` |
| `pyobjc-core`, `pyobjc-framework-avfoundation`, `pyobjc-framework-cocoa`, `pyobjc-framework-speech` | macOS Apple Speech & frameworks (`sys_platform == 'darwin'`) | `uv pip install pyobjc-core pyobjc-framework-avfoundation pyobjc-framework-cocoa pyobjc-framework-speech` |
| `pytest>=9.1.1`, `pyinstaller>=6.22.3`, `faster-whisper>=1.2.1` | Testing, packaging, and source-run English fallback | `uv pip install "pytest>=9.1.1" "pyinstaller>=6.22.3" "faster-whisper>=1.2.1"` |

---

## Downloading the Models

### One-Command Download & Check (Recommended)
Run this script to download every model from GitHub and Hugging Face and verify every file's size and SHA-256 checksum:
```bash
uv run python scripts/download_models.py
```
To verify already-downloaded models without downloading again:
```bash
uv run python scripts/download_models.py --check-only
```
(Optional flags: `--skip-qwen` to skip the 1.83 GB translator, `--with-whisper` to also fetch `faster-whisper` `small.en`.)

### Model Files, Sizes, and Sources

Models are stored under:
- **macOS:** `~/Library/Application Support/JustNotes/models/` (also reads `~/Library/Application Support/JustTalk/models/` read-only if installed)
- **Windows:** `%APPDATA%\JustNotes\models\` (also reads `%APPDATA%\JustTalk\models\` read-only if installed)

1. **Kriti Nepali Speech (`kriti-onnx-v1`, ~475 MB total)** — from GitHub [`sahasbelbase/kriti`](https://github.com/sahasbelbase/kriti/releases/tag/onnx-v1):
   - Files in `models/kriti-onnx-v1/`:
     - `encoder.onnx`
     - `decoder.onnx`
     - `joint.onnx`
     - `model_config.json`
     - `tokens.json`
     - `punctuation_head.json`
   - Verified against `https://github.com/sahasbelbase/kriti/releases/download/onnx-v1/SHA256SUMS.txt`.

2. **On-Device Nepali→English Translator (`justtalk-qwen3-1.7b-v6.2-Q8_0.gguf`, 1.83 GB / 1,834,426,656 bytes)** — from Hugging Face [`SahasBelbase/justtalk-qwen3-1.7b-gguf`](https://huggingface.co/SahasBelbase/justtalk-qwen3-1.7b-gguf):
   - Path: `models/local-ai/justtalk-qwen3-1.7b-v6.2-Q8_0.gguf`
   - URL: `https://huggingface.co/SahasBelbase/justtalk-qwen3-1.7b-gguf/resolve/main/justtalk-qwen3-1.7b-v6.2-Q8_0.gguf`
   - SHA-256: `f5cca61f76b4e9a5195f1345f52ae3dd19f05670e82ffa9140b5e6521989980e`

3. **CAM++ Speaker Identification (`voxceleb_CAM++.onnx`, ~28 MB)** — from Hugging Face [`Wespeaker/wespeaker-voxceleb-campplus`](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus):
   - Path: `models/wespeaker/voxceleb_CAM++.onnx`
   - URL: `https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx`
   - SHA-256: `b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad`

### Automated Full OS Setup Scripts
- **macOS:** `bash scripts/setup_mac.sh`
- **Windows:** `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1`

See [CLAUDE.md](CLAUDE.md) for AI assistant instructions and troubleshooting.

---

## Quick Start

### Run the built app (macOS)
Open `dist/Just Notes.app` (or install from `dist/JustNotes-macOS.dmg`).

If macOS blocks the app on first launch:
```bash
xattr -cr "dist/Just Notes.app"
open "dist/Just Notes.app"
```

### Run from source
```bash
uv run python packaging/launch.py
```

## Build

### macOS (`.app` and `.dmg`)
```bash
bash packaging/mac/build_app.sh
```
Outputs `dist/Just Notes.app` and `dist/JustNotes-macOS.dmg`.

### Windows (`.exe`)
PyInstaller builds for the host OS, so the Windows executable must be built on Windows:
```powershell
uv sync
uv run pyinstaller --clean -y --distpath dist --workpath build/pyinstaller packaging/justnotes.spec
```

## Run Tests

```bash
uv run pytest -q
```

## Credits

Speech and AI components are adapted from [Just Talk](https://github.com/sahasbelbase/JustTalk) (Kriti offline Nepali, Apple Speech, mixed Nepali + English routing, on-device Qwen translator, and CAM++ speaker embeddings).

# Just Notes

**Website:** [sahasbelbase.github.io/JustNotes](https://sahasbelbase.github.io/JustNotes/) · **Downloads:** [GitHub Releases](https://github.com/sahasbelbase/JustNotes/releases/latest)

Local-first meeting and voice notes in **Nepali**, **English**, or a mix of both. Record room or call audio, get a speaker-labeled transcript using on-device team voiceprints, generate structured English notes (summary, decisions, action items with owner and deadline, open questions), search locally with SQLite FTS5, export Markdown (`.md`), and optionally connect a local-only `127.0.0.1` MCP server for Claude or an opt-in Cloud LLM.

---

## Option 1: Prebuilt Installers (Recommended)

Download the latest release for your OS from [**GitHub Releases**](https://github.com/sahasbelbase/JustNotes/releases/latest) (all assets are checksummed in `SHA256SUMS.txt`).

### Apple (macOS 14+)
1. Download **`JustNotes-macOS.dmg`** (or `JustNotes-macOS-app.zip`).
2. Open the `.dmg` and drag **Just Notes.app** into **Applications**.
3. If macOS Gatekeeper blocks an unsigned build on first launch, clear the quarantine attribute and open it:
   ```bash
   xattr -cr "/Applications/Just Notes.app"
   open "/Applications/Just Notes.app"
   ```
4. Grant **Microphone** (and **Speech Recognition** / **Screen & System Audio Recording** if recording calls) when prompted.

### Windows (Windows 10 / 11)
1. Download **`JustNotes-Windows.zip`**.
2. Extract the archive and run **`JustNotes\JustNotes.exe`**.
3. Ensure a default microphone is enabled in Windows Sound Settings (and install the Microsoft Visual C++ Redistributable if missing on a fresh system).

### Linux (x86_64)
1. Install PortAudio (and standard Qt/XCB libraries if not already present):
   ```bash
   sudo apt update && sudo apt install -y libportaudio2 libxcb-cursor0
   ```
2. Download **`JustNotes-Linux.tar.gz`**, extract it, and launch:
   ```bash
   tar -xzf JustNotes-Linux.tar.gz
   ./JustNotes/JustNotes
   ```

> **Models on first run:** Packaged apps do not bundle the 2+ GB of speech/AI weights inside the installer. If you already have [Just Talk](https://github.com/sahasbelbase/JustTalk) installed, Just Notes reuses its models read-only without re-downloading. Otherwise, you can download models in-app or via `uv run python scripts/download_models.py` (see below).

---

## Option 2: Install from Source (`uv` + `scripts/download_models.py`)

Just Notes requires **Python 3.11+** (pinned to `3.11` in `.python-version`) and uses [`uv`](https://docs.astral.sh/uv/).

### 1. Install `uv` and sync dependencies

- **Apple (macOS):**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  git clone https://github.com/sahasbelbase/JustNotes.git
  cd JustNotes
  uv python install 3.11
  uv sync
  ```
  *(Shortcut: `bash scripts/setup_mac.sh` runs `uv sync`, downloads Kriti + CAM++, compiles Swift helpers if `swiftc` is installed, and runs `pytest`.)*

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  git clone https://github.com/sahasbelbase/JustNotes.git
  cd JustNotes
  uv python install 3.11
  uv sync
  ```
  *(Shortcut: `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1` sets up Python, dependencies, models including Whisper `small.en`, and runs `pytest`.)*

- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt update && sudo apt install -y libportaudio2 libxcb-cursor0
  curl -LsSf https://astral.sh/uv/install.sh | sh
  git clone https://github.com/sahasbelbase/JustNotes.git
  cd JustNotes
  uv python install 3.11
  uv sync
  ```

### 2. Download & Verify Models

Run the one-command downloader to fetch all required models from GitHub and Hugging Face and verify every file's size and SHA-256 checksum:
```bash
uv run python scripts/download_models.py
```

Useful flags:
- `--check-only` — verify already-downloaded models without downloading again
- `--skip-qwen` — skip the 1.83 GB Qwen3-1.7B Nepali→English translator (e.g., if using Cloud LLM)
- `--with-whisper` — also download `faster-whisper` `small.en` (recommended on Windows, Linux, and macOS source runs where Apple Speech isn't granted to terminal Python)

### 3. Launch the App

```bash
uv run python packaging/launch.py
```

---

## Models & Storage Locations

Models are stored in Just Notes' data directory (and Just Talk's models directory is checked read-only as a fallback):
- **macOS / POSIX (`just_notes/paths.py`):** `~/Library/Application Support/JustNotes/models/` (fallback: `~/Library/Application Support/JustTalk/models/`)
- **Windows:** `%APPDATA%\JustNotes\models\` (fallback: `%APPDATA%\JustTalk\models\`)

1. **Kriti Nepali Speech (`kriti-onnx-v1`, ~475 MB total)** — from GitHub [`sahasbelbase/kriti`](https://github.com/sahasbelbase/kriti/releases/tag/onnx-v1):
   - Files in `models/kriti-onnx-v1/`: `encoder.onnx`, `decoder.onnx`, `joint.onnx`, `model_config.json`, `tokens.json`, `punctuation_head.json`
   - Verified against `https://github.com/sahasbelbase/kriti/releases/download/onnx-v1/SHA256SUMS.txt`.
2. **On-Device Nepali→English Translator (`justtalk-qwen3-1.7b-v6.2-Q8_0.gguf`, 1.83 GB / 1,834,426,656 bytes)** — from Hugging Face [`SahasBelbase/justtalk-qwen3-1.7b-gguf`](https://huggingface.co/SahasBelbase/justtalk-qwen3-1.7b-gguf):
   - Path: `models/local-ai/justtalk-qwen3-1.7b-v6.2-Q8_0.gguf`
   - SHA-256: `f5cca61f76b4e9a5195f1345f52ae3dd19f05670e82ffa9140b5e6521989980e`
3. **CAM++ Speaker Identification (`voxceleb_CAM++.onnx`, ~28 MB)** — from Hugging Face [`Wespeaker/wespeaker-voxceleb-campplus`](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus):
   - Path: `models/wespeaker/voxceleb_CAM++.onnx`
   - SHA-256: `b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad`
4. **Optional Note-Writing & English Models:**
   - **Apple Intelligence** (macOS) or local GGUF (`models/local-ai/gemma-4-E4B-it-Q8_0.gguf`, `Qwen3.5-9B-Q4_K_M.gguf`, `Qwen3.5-4B-Q8_0.gguf`) via `llama-cpp-python`
   - **Cloud LLM (opt-in, off by default):** any OpenAI-compatible `/v1` API configured in **Settings** (API key saved with `0600` permissions)
   - **Whisper `small.en` (`--with-whisper`):** English fallback when Apple Speech is unavailable

---

## Local-Only MCP Server (Claude Integration)

Just Notes includes a read-only MCP server (off by default) bound strictly to `127.0.0.1` (`just_notes/mcp_server.py`) exposing `list_meetings`, `search_meetings`, `get_meeting`, and `list_open_action_items`.

Enable it in **Settings**, then add this to your local Claude MCP config:
```json
{
  "mcpServers": {
    "just-notes": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```
Or run over stdio: `uv run python -m just_notes.mcp_server`.

---

## Build Locally

### macOS (`.app` and `.dmg`)
```bash
bash packaging/mac/build_app.sh
```
Outputs `dist/Just Notes.app` and `dist/JustNotes-macOS.dmg`.

### Windows (`.exe` / `.zip`)
```powershell
uv sync
uv run pyinstaller --clean -y --onedir --windowed --name JustNotes `
  --add-data "just_notes/app/assets;just_notes/app/assets" `
  --collect-data faster_whisper packaging/launch.py
```

### Linux (`.tar.gz`)
```bash
uv sync
uv run pyinstaller --clean -y --onedir --windowed --name JustNotes \
  --add-data "just_notes/app/assets:just_notes/app/assets" \
  --collect-data faster_whisper packaging/launch.py
tar -C dist -czf dist/JustNotes-Linux.tar.gz JustNotes
```

---

## Run Tests

```bash
QT_QPA_PLATFORM=offscreen uv run pytest -q
```

See [CLAUDE.md](CLAUDE.md) for architecture details and troubleshooting.

## Credits

Speech and AI components are adapted from [Just Talk](https://github.com/sahasbelbase/JustTalk) (Kriti offline Nepali, Apple Speech, mixed Nepali + English routing, on-device Qwen translator, and CAM++ speaker embeddings).

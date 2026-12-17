# Just Notes

Local-first meeting and voice notes in **Nepali**, **English**, or a mix of both. Record audio, get a speaker-labeled transcript, generate structured notes (summary, key points, decisions, action items), copy or export as Markdown (`.md`), and optionally hear notes read in your own voice.

## Quick Start (macOS)

### Run the built app
Open `dist/Just Notes.app` (or install from `dist/JustNotes-macOS.dmg`).

If macOS blocks the app on first launch:
```bash
xattr -cr "dist/Just Notes.app"
open "dist/Just Notes.app"
```

### Run from source
```bash
uv sync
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

Speech and AI components are adapted from [Just Talk](https://github.com/sahasbelbase/JustTalk) (Kriti offline Nepali, Apple Speech, pause splitting, mixed Nepali + English routing, on-device model, and CAM++ speaker embeddings).

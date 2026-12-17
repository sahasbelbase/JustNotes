#!/usr/bin/env bash
# Setup Just Notes on macOS, download required models, and verify everything works.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

SKIP_MODELS=0
WITH_LOCAL_AI=0
for arg in "$@"; do
    case "$arg" in
        --skip-models) SKIP_MODELS=1 ;;
        --with-local-ai) WITH_LOCAL_AI=1 ;;
        -h|--help)
            echo "Usage: bash scripts/setup_mac.sh [--skip-models] [--with-local-ai]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

echo "==> Checking uv"
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Installing Python 3.11 and dependencies"
uv python install 3.11
uv sync

if [ "$SKIP_MODELS" -eq 0 ]; then
    echo "==> Downloading and verifying models"
    if [ "$WITH_LOCAL_AI" -eq 1 ]; then
        uv run python scripts/download_models.py
    else
        uv run python scripts/download_models.py --skip-qwen
    fi
fi

if command -v swiftc >/dev/null 2>&1; then
    echo "==> Checking Swift helpers"
    mkdir -p "$HOME/Library/Application Support/JustNotes/bin"
    swiftc -O -o "$HOME/Library/Application Support/JustNotes/bin/call_audio" just_notes/audio/call_audio.swift || true
    swiftc -O -o "$HOME/Library/Application Support/JustNotes/bin/apple_fm" just_notes/notes/apple_fm.swift || true
fi

echo "==> Verifying imports"
uv run python -c "import PySide6, onnxruntime, numpy, scipy, sounddevice; import just_notes; print('Imports OK')"

echo "==> Running test suite"
QT_QPA_PLATFORM=offscreen uv run pytest -q

echo "=== macOS setup verified successfully ==="
echo "Run the app: uv run python packaging/launch.py"

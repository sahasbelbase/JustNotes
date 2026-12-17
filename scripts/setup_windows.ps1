# Setup Just Notes on Windows, download required models, and verify everything works.
param(
    [switch]$SkipModels,
    [switch]$WithLocalAI
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

Write-Host "==> Checking uv"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "==> Installing Python 3.11 and dependencies"
uv python install 3.11
uv sync

if (-not $SkipModels) {
    Write-Host "==> Downloading and verifying models"
    if ($WithLocalAI) {
        uv run python scripts/download_models.py --with-whisper
        try {
            uv pip install llama-cpp-python
        } catch {
            Write-Warning "Could not install llama-cpp-python automatically. You can still use Cloud LLM in Settings."
        }
    } else {
        uv run python scripts/download_models.py --skip-qwen --with-whisper
    }
}

Write-Host "==> Verifying imports"
uv run python -c "import PySide6, onnxruntime, numpy, scipy, sounddevice; import just_notes; print('Imports OK')"

Write-Host "==> Running test suite"
$env:QT_QPA_PLATFORM = "offscreen"
uv run pytest -q

Write-Host "=== Windows setup verified successfully ==="
Write-Host "Run the app: uv run python packaging/launch.py"

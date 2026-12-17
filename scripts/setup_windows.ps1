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
    $ModelsOwn = Join-Path $env:APPDATA "JustNotes\models"
    $ModelsJT = Join-Path $env:APPDATA "JustTalk\models"
    New-Item -ItemType Directory -Force -Path $ModelsOwn | Out-Null

    function Download-IfMissing {
        param([string]$RelPath, [string]$Url)
        $OwnPath = Join-Path $ModelsOwn $RelPath
        $JTPath = Join-Path $ModelsJT $RelPath
        if ((Test-Path $OwnPath) -or (Test-Path $JTPath)) {
            Write-Host "  [ok] $RelPath"
            return
        }
        Write-Host "  [dl] $RelPath"
        $Parent = Split-Path -Parent $OwnPath
        New-Item -ItemType Directory -Force -Path $Parent | Out-Null
        $Tmp = "$OwnPath.tmp"
        Invoke-WebRequest -Uri $Url -OutFile $Tmp -UseBasicParsing
        Move-Item -Force $Tmp $OwnPath
    }

    Write-Host "==> Checking required speech & speaker models"
    $KritiBase = "https://github.com/sahasbelbase/kriti/releases/download/onnx-v1"
    foreach ($f in @("encoder.onnx", "decoder.onnx", "joint.onnx", "model_config.json", "tokens.json", "punctuation_head.json")) {
        Download-IfMissing "kriti-onnx-v1\$f" "$KritiBase/$f"
    }
    Download-IfMissing "wespeaker\voxceleb_CAM++.onnx" "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx"

    if ($WithLocalAI) {
        Write-Host "==> Checking local Qwen translator (~1.8 GB) and llama-cpp-python"
        Download-IfMissing "local-ai\justtalk-qwen3-1.7b-v6.2-Q8_0.gguf" "https://huggingface.co/SahasBelbase/justtalk-qwen3-gguf/resolve/main/justtalk-qwen3-1.7b-v6.2-Q8_0.gguf"
        try {
            uv pip install llama-cpp-python
        } catch {
            Write-Warning "Could not install llama-cpp-python automatically. You can still use Cloud LLM in Settings."
        }
    }
}

Write-Host "==> Verifying imports"
uv run python -c "import PySide6, onnxruntime, numpy, scipy, sounddevice; import just_notes; print('Imports OK')"

Write-Host "==> Running test suite"
$env:QT_QPA_PLATFORM = "offscreen"
uv run pytest -q

Write-Host "=== Windows setup verified successfully ==="
Write-Host "Run the app: uv run python packaging/launch.py"

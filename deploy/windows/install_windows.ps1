#Requires -Version 5.1
<#
.SYNOPSIS
Reproducible Native Windows Installer & Offline Setup for JARVIS Trace (Deployment A).
#>
param(
    [string]$PythonExe = "python",
    [switch]$OfflineOnly
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot
try {
    Write-Host "[JARVIS Trace Windows Setup] Repo root: $RepoRoot"
    if (-not (Test-Path ".venv-vision\Scripts\python.exe")) {
        Write-Host "Creating isolated virtual environment .venv-vision..."
        & $PythonExe -m venv .venv-vision
    }
    $VenvPy = Join-Path $RepoRoot ".venv-vision\Scripts\python.exe"
    if (-not $OfflineOnly) {
        & $VenvPy -m pip install --upgrade pip
        & $VenvPy -m pip install -r requirements.txt sahi rapidfuzz qwen-vl-utils rapidocr-onnxruntime kornia redis rq
        & $VenvPy scripts\download_models.py --only yolo11n yolo11s openclip-vit-b-32-laion2b qwen3-vl-2b-instruct
    }
    Write-Host "Building React production frontend..."
    Push-Location (Join-Path $RepoRoot "frontend")
    try {
        npm.cmd ci --no-audit --no-fund
        npm.cmd run build
    } finally { Pop-Location }

    Write-Host "Verifying CUDA and offline model readiness..."
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    & $VenvPy -c "import torch, ultralytics, open_clip, transformers; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
    Write-Host "[JARVIS Trace Windows Setup] Complete."
} finally { Pop-Location }

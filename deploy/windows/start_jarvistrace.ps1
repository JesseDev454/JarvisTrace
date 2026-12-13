#Requires -Version 5.1
<#
.SYNOPSIS
Graceful Native Windows Startup & Health Check for JARVIS Trace (Deployment A).
#>
param(
    [int]$Port = 8770,
    [int]$VisionWorkerPort = 8780,
    [string]$MediaMTXPath = "",
    [switch]$StartVisionWorker = $false,
    [switch]$EnableFineGrained = $false,
    [switch]$Offline = $true
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$VenvPy = Join-Path $RepoRoot ".venv-vision\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { $VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe" }

$PidFile = Join-Path $RepoRoot "outputs\windows_service_pids.json"
New-Item -ItemType Directory -Force -Path (Split-Path $PidFile) | Out-Null

if ($Offline) {
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:YOLO_AUTOINSTALL = "false"
}
if ($EnableFineGrained) {
    if (!$StartVisionWorker) { throw "EnableFineGrained requires StartVisionWorker" }
    $env:JARVISTRACE_FG_BACKEND = "postgres"
    $env:JARVISTRACE_RETRIEVAL_STACK = "d2"
    $env:JARVISTRACE_VERIFICATION_STRATEGY = "hybrid_staged"
    $env:JARVISTRACE_AUX_MODELS_DIR = (Join-Path $RepoRoot "outputs\GateC")
    $env:JARVISTRACE_VISION_JOB_LOOP = "1"
    $env:JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING = "1"
}

$pids = @{ started_at_utc = (Get-Date).ToUniversalTime().ToString("o"); port = $Port }
if ($StartVisionWorker) {
    if (-not $env:JARVISTRACE_INTERNAL_WORKER_TOKEN) {
        $env:JARVISTRACE_INTERNAL_WORKER_TOKEN = [guid]::NewGuid().ToString("N")
    }
    $env:JARVISTRACE_VISION_WORKER_URL = "http://127.0.0.1:$VisionWorkerPort"
    Write-Host "Starting JARVIS Trace GPU Vision Worker on http://127.0.0.1:$VisionWorkerPort ..."
    $vwProc = Start-Process -FilePath $VenvPy -ArgumentList @(
        "-m", "uvicorn", "src.fine_grained.vision_worker_app:create_vision_worker_app",
        "--factory", "--host", "127.0.0.1", "--port", "$VisionWorkerPort"
    ) -WorkingDirectory $RepoRoot -PassThru -WindowStyle Hidden
    $pids.vision_worker = $vwProc.Id
}

Write-Host "Starting JARVIS Trace FastAPI server on http://127.0.0.1:$Port ..."
$apiProc = Start-Process -FilePath $VenvPy -ArgumentList @("-m", "src.stage12", "--port", "$Port") `
    -WorkingDirectory $RepoRoot -PassThru -WindowStyle Hidden

$pids.api = $apiProc.Id
if ($MediaMTXPath -and (Test-Path $MediaMTXPath)) {
    $env:JARVISTRACE_MEDIAMTX_HOOK_PORT = "$Port"
    $mtxCfg = Join-Path $RepoRoot "config\mediamtx\mediamtx.yml"
    $mtxProc = Start-Process -FilePath $MediaMTXPath -ArgumentList @($mtxCfg) `
        -WorkingDirectory $RepoRoot -PassThru -WindowStyle Hidden
    $pids.mediamtx = $mtxProc.Id
}
$pids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

# Wait up to 20s for health check
$healthy = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 1
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/system/health" -UseBasicParsing -TimeoutSec 3
        if ($resp.StatusCode -eq 200) { $healthy = $true; break }
    } catch {}
}
if (-not $healthy) {
    throw "JARVIS Trace API failed health check on port $Port"
}
Write-Host "JARVIS Trace healthy at http://127.0.0.1:$Port (PID=$($apiProc.Id))"

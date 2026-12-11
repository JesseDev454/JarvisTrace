#Requires -Version 5.1
<#
.SYNOPSIS
Graceful Native Windows Shutdown for JARVIS Trace services (Deployment A).
#>
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PidFile = Join-Path $RepoRoot "outputs\windows_service_pids.json"
if (-not (Test-Path $PidFile)) {
    Write-Host "No active JARVIS Trace PID file found."
    exit 0
}
$info = Get-Content $PidFile -Raw | ConvertFrom-Json
foreach ($key in @("api", "worker", "vision_worker", "mediamtx")) {
    $procId = $info.$key
    if ($procId) {
        $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $procId"
        $expected = @{api="src.stage12 ";worker="src.stage12_worker";vision_worker="src.fine_grained.vision_worker_app";mediamtx="mediamtx.yml"}
        if ($p -and $proc.CommandLine -and $proc.CommandLine.Contains($expected[$key])) {
            Write-Host "Stopping $key (PID $procId)..."
            Stop-Process -Id $procId -ErrorAction SilentlyContinue
        }
    }
}
Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "JARVIS Trace stopped cleanly."

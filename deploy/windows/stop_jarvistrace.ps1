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
foreach ($key in @("api", "worker", "mediamtx")) {
    $procId = $info.$key
    if ($procId) {
        $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
        if ($p) {
            Write-Host "Stopping $key (PID $procId)..."
            Stop-Process -Id $procId -ErrorAction SilentlyContinue
        }
    }
}
Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "JARVIS Trace stopped cleanly."

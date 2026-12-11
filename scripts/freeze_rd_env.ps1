#Requires -Version 5.1
<#
.SYNOPSIS
Generate reproducible environment lockfiles for JARVIS Trace R&D (.venv-vision).
#>
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPy = Join-Path $RepoRoot ".venv-vision\Scripts\python.exe"
$LockOut = Join-Path $RepoRoot "requirements-rd-lock.txt"
& $VenvPy -m pip freeze | Sort-Object | Set-Content -Path $LockOut -Encoding UTF8
Write-Host "Wrote lockfile -> $LockOut"

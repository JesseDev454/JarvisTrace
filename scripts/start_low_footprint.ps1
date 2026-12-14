<#
.SYNOPSIS
    Low-footprint preflight and startup helper for JARVIS Trace on an 8 GB VRAM / 40 GB RAM Windows host.

.DESCRIPTION
    Audits host RAM & GPU VRAM consumers (non-destructively; never terminates unrelated user apps),
    checks .wslconfig memory bounds, applies minimal-footprint environment variables (fail-fast CUDA,
    bounded CPU threads, tiered_realtime + motion-aware sampling, optional VLM prewarm), and starts
    or stops JARVIS Trace in either Native Windows mode (lowest host RAM) or Docker Linux-volume mode.

.EXAMPLE
    .\scripts\start_low_footprint.ps1 -PreflightOnly
    .\scripts\start_low_footprint.ps1 -Mode Native -Profile IndexingFirst -DryRun
    .\scripts\start_low_footprint.ps1 -Mode Docker -Profile SearchFirst
    .\scripts\start_low_footprint.ps1 -Mode Native -Stop
#>
[CmdletBinding()]
param(
    [ValidateSet("Native", "Docker")]
    [string]$Mode = "Native",

    [ValidateSet("IndexingFirst", "SearchFirst")]
    [string]$Profile = "IndexingFirst",

    [switch]$PreflightOnly,
    [switch]$DryRun,
    [switch]$Stop,

    [int]$ApiPort = 8000,
    [int]$WorkerPort = 8010,
    [double]$MinFreeRamGiB = 12.0,
    [double]$MinFreeVramMiB = 5600.0,
    [string]$PythonExe = "C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\.venv-vision\Scripts\python.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PidFile = Join-Path $RepoRoot "outputs\PerfOpt\low_footprint_pids.json"

function Get-HostFootprint {
    $os = Get-CimInstance Win32_OperatingSystem
    $totalRamGiB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
    $freeRamGiB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    $usedRamGiB = [math]::Round($totalRamGiB - $freeRamGiB, 2)

    $gpuInfo = $null
    $gpuProcs = @()
    try {
        $rawGpu = @(& nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader,nounits 2>$null)
        if ($LASTEXITCODE -eq 0 -and $rawGpu.Count -gt 0 -and -not [string]::IsNullOrWhiteSpace($rawGpu[0])) {
            $parts = $rawGpu[0] -split ","
            if ($parts.Count -ge 4) {
                $gpuInfo = [pscustomobject]@{
                    Name      = $parts[0].Trim()
                    UsedMiB   = [double]$parts[1].Trim()
                    FreeMiB   = [double]$parts[2].Trim()
                    TotalMiB  = [double]$parts[3].Trim()
                    FreeGiB   = [math]::Round(([double]$parts[2].Trim()) / 1024.0, 2)
                }
            }
        }
    } catch {
        $gpuInfo = $null
    }
    try {
        $rawApps = @(& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>$null)
        if ($LASTEXITCODE -eq 0 -and $rawApps.Count -gt 0) {
            foreach ($line in $rawApps) {
                if ([string]::IsNullOrWhiteSpace($line)) { continue }
                $p = $line -split ","
                if ($p.Count -ge 3) {
                    $gpuProcs += [pscustomobject]@{
                        Pid     = $p[0].Trim()
                        Process = (Split-Path $p[1].Trim() -Leaf)
                        UsedMiB = [double]$p[2].Trim()
                    }
                }
            }
        }
    } catch {
        $gpuProcs = @()
    }

    $topRam = Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 8 | ForEach-Object {
        [pscustomobject]@{
            Name   = $_.ProcessName
            Pid    = $_.Id
            RamMiB = [math]::Round($_.WorkingSet64 / 1MB, 1)
        }
    }

    $wslCfg = Join-Path $env:USERPROFILE ".wslconfig"
    $wslHasMemoryCap = $false
    if (Test-Path $wslCfg) {
        $wslText = Get-Content $wslCfg -Raw -ErrorAction SilentlyContinue
        if ($wslText -match "(?im)^\s*memory\s*=") { $wslHasMemoryCap = $true }
    }

    return [pscustomobject]@{
        TotalRamGiB     = $totalRamGiB
        UsedRamGiB      = $usedRamGiB
        FreeRamGiB      = $freeRamGiB
        Gpu             = $gpuInfo
        GpuComputeApps  = $gpuProcs
        TopRamProcesses = $topRam
        WslConfigPath   = $wslCfg
        WslHasMemoryCap = $wslHasMemoryCap
    }
}

function Build-LowFootprintEnv {
    param([string]$SelectedProfile)
    $warmVlm = if ($SelectedProfile -eq "SearchFirst") { "1" } else { "0" }
    $auxDir = Join-Path $RepoRoot "outputs\GateC"
    if (-not (Test-Path (Join-Path $auxDir "raft.pth"))) {
        $rdAux = "C:\Users\hp\Documents\ChatGPT\jarvistrace-rd\outputs\GateC"
        if (Test-Path (Join-Path $rdAux "raft.pth")) { $auxDir = $rdAux }
    }
    return [ordered]@{
        HF_HUB_OFFLINE                  = "1"
        YOLO_AUTOINSTALL                = "false"
        JARVISTRACE_AUX_MODELS_DIR      = $auxDir
        JARVISTRACE_ALLOW_CPU_FALLBACK  = "0"
        JARVISTRACE_VRAM_HEADROOM_MB    = "512"
        JARVISTRACE_INDEXING_TIER       = "tiered_realtime"
        JARVISTRACE_MOTION_SAMPLING     = "1"
        JARVISTRACE_SAMPLE_EVERY_SECONDS = "2.0"
        JARVISTRACE_WARM_VLM            = $warmVlm
        JARVISTRACE_WORKER_CONCURRENCY  = "1"
        JARVISTRACE_SEARCH_PREWARM      = "0"
        PYTORCH_CUDA_ALLOC_CONF         = "expandable_segments:True"
        OMP_NUM_THREADS                 = "4"
        MKL_NUM_THREADS                 = "4"
        OPENBLAS_NUM_THREADS            = "4"
        NUMEXPR_NUM_THREADS             = "4"
    }
}

if ($Stop) {
    if ($Mode -eq "Docker") {
        Write-Host "[low-footprint] Stopping Docker Compose stack..."
        docker compose -f (Join-Path $RepoRoot "deploy\docker-compose.yml") down
        if ($LASTEXITCODE -ne 0) { throw "docker compose down failed ($LASTEXITCODE)" }
    } else {
        if (Test-Path $PidFile) {
            $state = Get-Content $PidFile -Raw | ConvertFrom-Json
            foreach ($entry in @($state.worker_pid, $state.api_pid)) {
                if ($entry) {
                    $proc = Get-Process -Id ([int]$entry) -ErrorAction SilentlyContinue
                    if ($proc) {
                        Write-Host "[low-footprint] Stopping JARVIS Trace PID $entry ($($proc.ProcessName))..."
                        Stop-Process -Id ([int]$entry) -Force -ErrorAction SilentlyContinue
                    }
                }
            }
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        } else {
            Write-Host "[low-footprint] No PID file found at $PidFile."
        }
    }
    exit 0
}

$fp = Get-HostFootprint
$envMap = Build-LowFootprintEnv -SelectedProfile $Profile
$warnings = @()
if ($fp.FreeRamGiB -lt $MinFreeRamGiB) {
    $warnings += "Free RAM is $($fp.FreeRamGiB) GiB (recommended >= $MinFreeRamGiB GiB). Close unused browsers/IDEs/media tools before physical camera capture."
}
if ($fp.Gpu -and $fp.Gpu.FreeMiB -lt $MinFreeVramMiB) {
    $warnings += "Free GPU VRAM is $($fp.Gpu.FreeMiB) MiB (recommended >= $MinFreeVramMiB MiB). Close GPU-accelerated desktop apps before capture."
}
if ($Mode -eq "Docker" -and -not $fp.WslHasMemoryCap) {
    $warnings += "$($fp.WslConfigPath) has no explicit memory= cap; recommend setting memory=8GB and autoMemoryReclaim=gradual to prevent WSL2 page-cache bloat."
}

Write-Host "=== JARVIS Trace Low-Footprint Preflight ($Mode / $Profile) ==="
Write-Host ("Host RAM : {0} GiB used / {1} GiB free / {2} GiB total" -f $fp.UsedRamGiB, $fp.FreeRamGiB, $fp.TotalRamGiB)
if ($fp.Gpu) {
    Write-Host ("Host GPU : {0} | {1} MiB used / {2} MiB free ({3} GiB) / {4} MiB total" -f $fp.Gpu.Name, $fp.Gpu.UsedMiB, $fp.Gpu.FreeMiB, $fp.Gpu.FreeGiB, $fp.Gpu.TotalMiB)
} else {
    Write-Host "Host GPU : nvidia-smi unavailable"
}
Write-Host "Top Host RAM Consumers (informational; never terminated automatically):"
$fp.TopRamProcesses | Format-Table -AutoSize | Out-String | Write-Host
if ($fp.GpuComputeApps.Count -gt 0) {
    Write-Host "Active GPU Compute Processes:"
    $fp.GpuComputeApps | Format-Table -AutoSize | Out-String | Write-Host
}
Write-Host "Configured Low-Footprint Environment:"
foreach ($k in $envMap.Keys) {
    Write-Host ("  {0}={1}" -f $k, $envMap[$k])
}
if ($warnings.Count -gt 0) {
    Write-Warning "Host Footprint Advisories:"
    foreach ($w in $warnings) { Write-Warning "  - $w" }
} else {
    Write-Host "[OK] Host RAM and GPU VRAM headroom meet low-footprint physical-testing budgets."
}

if ($PreflightOnly -or $DryRun) {
    Write-Host "[low-footprint] Preflight/DryRun complete (no services launched)."
    exit 0
}

foreach ($k in $envMap.Keys) {
    [Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
}

if ($Mode -eq "Docker") {
    Write-Host "[low-footprint] Launching Docker Compose with native Linux ext4 model volumes..."
    docker compose -f (Join-Path $RepoRoot "deploy\docker-compose.yml") up -d
    if ($LASTEXITCODE -ne 0) { throw "docker compose up failed ($LASTEXITCODE)" }
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    throw "Python interpreter not found: $PythonExe"
}
$rdRoot = Split-Path (Split-Path (Split-Path $PythonExe -Parent) -Parent) -Parent
$env:PYTHONPATH = "$rdRoot\outputs\GateC\deps;$RepoRoot;$rdRoot\scene-search-prototype;$rdRoot\outputs\gateB\deps"
$env:JARVISTRACE_VISION_WORKER_URL = "http://127.0.0.1:$WorkerPort"

New-Item -ItemType Directory -Force -Path (Split-Path $PidFile -Parent) | Out-Null
$workerLog = Join-Path $RepoRoot "outputs\PerfOpt\low_footprint_worker.log"
$apiLog = Join-Path $RepoRoot "outputs\PerfOpt\low_footprint_api.log"

$wProc = Start-Process -FilePath $PythonExe -ArgumentList @("-m", "uvicorn", "src.fine_grained.vision_worker_app:app", "--host", "127.0.0.1", "--port", "$WorkerPort") -WorkingDirectory $RepoRoot -RedirectStandardOutput $workerLog -RedirectStandardError "$workerLog.err" -PassThru
$aProc = Start-Process -FilePath $PythonExe -ArgumentList @("-m", "uvicorn", "src.stage12:app", "--host", "127.0.0.1", "--port", "$ApiPort") -WorkingDirectory $RepoRoot -RedirectStandardOutput $apiLog -RedirectStandardError "$apiLog.err" -PassThru

@{
    mode       = $Mode
    profile    = $Profile
    worker_pid = $wProc.Id
    api_pid    = $aProc.Id
    worker_url = "http://127.0.0.1:$WorkerPort"
    api_url    = "http://127.0.0.1:$ApiPort"
    started_at = (Get-Date).ToUniversalTime().ToString("o")
} | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-Host "[low-footprint] Launched Native Windows services: worker PID=$($wProc.Id) (:$WorkerPort), api PID=$($aProc.Id) (:$ApiPort)."
Write-Host "[low-footprint] Stop cleanly with: .\scripts\start_low_footprint.ps1 -Mode Native -Stop"

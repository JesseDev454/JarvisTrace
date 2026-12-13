<#
.SYNOPSIS
    Sync local verified Hugging Face and auxiliary (PP-OCRv6 / RAFT) model caches into
    native Linux ext4 Docker named volumes (100% offline, zero internet downloads).
.DESCRIPTION
    Windows host bind mounts traverse the 9P/virtiofs bridge inside Docker Desktop, causing
    ~48-52s cold-start penalty when loading multi-gigabyte safetensors checkpoints (Qwen3-VL-2B).
    Copying pinned caches once into native Linux Docker volumes (model_cache, aux_model_cache)
    keeps inference 100% offline while delivering native Linux NVMe read speeds.
#>
param(
    [string]$HfVolume = "model_cache",
    [string]$AuxVolume = "aux_model_cache",
    [string]$HostHfHub = "$env:USERPROFILE\.cache\huggingface\hub",
    [string]$HostAuxDir = $(if ($env:JARVISTRACE_AUX_MODELS_DIR) { $env:JARVISTRACE_AUX_MODELS_DIR } else { (Join-Path (Split-Path $PSScriptRoot -Parent) "outputs\GateC") }),
    [string]$HelperImage = "jtgateb384-vision-worker:latest",
    [switch]$ForceResync
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $HostHfHub)) {
    throw "Host Hugging Face hub cache not found: $HostHfHub"
}
if (-not (Test-Path $HostAuxDir)) {
    throw "Host auxiliary models directory not found: $HostAuxDir"
}

$RequiredHfRepos = @(
    "models--omlab--omdet-turbo-swin-tiny-hf",
    "models--IDEA-Research--grounding-dino-tiny",
    "models--facebook--sam2.1-hiera-tiny",
    "models--google--siglip2-base-patch16-384",
    "models--Qwen--Qwen3-VL-2B-Instruct"
)

$RequiredAuxItems = @(
    "small_det",
    "small_rec",
    "small_det.receipt.json",
    "small_rec.receipt.json",
    "raft.pth"
)

Write-Host "[Sync] Ensuring native Linux Docker volumes: $HfVolume, $AuxVolume"
docker volume create $HfVolume | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Failed to create volume $HfVolume" }
docker volume create $AuxVolume | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Failed to create volume $AuxVolume" }

$t0 = Get-Date
$repoList = ($RequiredHfRepos -join " ")
$auxList = ($RequiredAuxItems -join " ")
$forceFlag = if ($ForceResync) { "1" } else { "0" }

Write-Host "[Sync] Syncing 5 pinned Gate D.2 HF repos offline into Linux ext4 volume '$HfVolume'..."
docker run --rm `
    -v "${HostHfHub}:/src_hf:ro" `
    -v "${HfVolume}:/dst_hf" `
    $HelperImage sh -c "set -e; for r in $repoList; do if [ ! -d /src_hf/`$r ]; then echo MISSING_SRC:`$r; exit 2; fi; if [ $forceFlag = 1 ] || [ ! -d /dst_hf/`$r/snapshots ]; then rm -rf /dst_hf/`$r; cp -a /src_hf/`$r /dst_hf/`$r; fi; done; du -sh /dst_hf"
if ($LASTEXITCODE -ne 0) { throw "Failed syncing HF cache into $HfVolume" }

Write-Host "[Sync] Syncing PP-OCRv6 & RAFT auxiliary assets offline into Linux ext4 volume '$AuxVolume'..."
docker run --rm `
    -v "${HostAuxDir}:/src_aux:ro" `
    -v "${AuxVolume}:/dst_aux" `
    $HelperImage sh -c "set -e; for item in $auxList; do if [ ! -e /src_aux/`$item ]; then echo MISSING_AUX:`$item; exit 2; fi; rm -rf /dst_aux/`$item; cp -a /src_aux/`$item /dst_aux/`$item; done; ls -la /dst_aux; du -sh /dst_aux"
if ($LASTEXITCODE -ne 0) { throw "Failed syncing auxiliary models into $AuxVolume" }

$elapsed = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2)
Write-Host "[Sync] Native Linux Docker model volumes verified offline in ${elapsed}s."

param(
    [ValidateSet('start','stop','smoke')][string]$Action = 'start',
    [string]$MediaMTX,
    [string]$VideoPath,
    [string]$CameraPath = 'CAM-TEST',
    [switch]$Crop,
    [string]$PhoneVideoPath
)
$ErrorActionPreference = 'Stop'
if ($VideoPath) { $VideoPath = (Resolve-Path -LiteralPath $VideoPath).Path }
if ($PhoneVideoPath) { $PhoneVideoPath = (Resolve-Path -LiteralPath $PhoneVideoPath).Path }
if ($MediaMTX) { $MediaMTX = (Resolve-Path -LiteralPath $MediaMTX).Path }
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $arguments = @('-m', 'src.demo_windows', $Action, '--camera-path', $CameraPath)
    if ($MediaMTX) { $arguments += @('--mediamtx', $MediaMTX) }
    if ($VideoPath) { $arguments += @('--video', $VideoPath) }
    if ($Crop) { $arguments += '--crop' }
    if ($PhoneVideoPath) { $arguments += @('--phone-video', $PhoneVideoPath) }
    & '.\.venv\Scripts\python.exe' @arguments
    exit $LASTEXITCODE
} finally { Pop-Location }

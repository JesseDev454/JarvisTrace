param()
$ErrorActionPreference = 'Stop'

$token = $env:JARVISTRACE_MEDIAMTX_TOKEN
if ([string]::IsNullOrWhiteSpace($token)) {
    throw 'JARVISTRACE_MEDIAMTX_TOKEN must be set in the MediaMTX process environment.'
}
if ([string]::IsNullOrWhiteSpace($env:MTX_PATH) -or [string]::IsNullOrWhiteSpace($env:MTX_SEGMENT_PATH)) {
    throw 'MediaMTX did not provide the completed stream and segment paths.'
}

$payload = @{
    path = $env:MTX_PATH
    segment_path = $env:MTX_SEGMENT_PATH
    notified_at = [DateTimeOffset]::UtcNow.ToString('o')
} | ConvertTo-Json -Compress

# Only the recorder completion hook writes a replayable notification. The
# worker never enumerates active recording files to guess whether they closed.
$pending = $null
if ($env:JARVISTRACE_SEGMENT_SPOOL) {
    $spool = [System.IO.Path]::GetFullPath($env:JARVISTRACE_SEGMENT_SPOOL)
    New-Item -ItemType Directory -Force -Path $spool | Out-Null
    $name = [guid]::NewGuid().ToString('N')
    $temporary = Join-Path $spool ($name + '.tmp')
    $pending = Join-Path $spool ($name + '.pending.json')
    [System.IO.File]::WriteAllText($temporary, $payload)
    [System.IO.File]::Move($temporary, $pending)
}

$port = 8770
if ($env:JARVISTRACE_MEDIAMTX_HOOK_PORT) {
    if (-not [int]::TryParse($env:JARVISTRACE_MEDIAMTX_HOOK_PORT, [ref]$port) -or $port -lt 1024 -or $port -gt 65535) {
        throw 'JARVISTRACE_MEDIAMTX_HOOK_PORT must be a valid local port.'
    }
}

for ($attempt = 0; $attempt -lt 4; $attempt++) {
    try {
        Invoke-RestMethod `
            -Method Post `
            -Uri "http://127.0.0.1:$port/api/mediamtx/segment" `
            -Headers @{ Authorization = "Bearer $token" } `
            -ContentType 'application/json' `
            -TimeoutSec 120 `
            -Body $payload | Out-Null
        if ($pending) { Remove-Item -LiteralPath $pending -ErrorAction SilentlyContinue }
        return
    } catch {
        $status = if ($_.Exception.Response) { [int]$_.Exception.Response.StatusCode } else { 0 }
        if ($attempt -eq 3 -or ($status -ge 400 -and $status -lt 500 -and $status -notin @(408, 429))) {
            throw
        }
        Start-Sleep -Seconds ([math]::Pow(2, $attempt))
    }
}

$ErrorActionPreference = 'Stop'
$closedAt = [DateTimeOffset]::UtcNow.ToString('o')
if (!$env:MTX_PATH -or !$env:MTX_SEGMENT_PATH -or !$env:JARVISTRACE_TS_FINALIZER_PYTHON) {
    throw 'The recorder did not supply the required closure context.'
}
& $env:JARVISTRACE_TS_FINALIZER_PYTHON -m src.ts_finalization record-closure --segment $env:MTX_SEGMENT_PATH --camera $env:MTX_PATH --closed-at $closedAt --confirmed-finalized
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

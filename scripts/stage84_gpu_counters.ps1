# GPU Engine counters are engine-local busy percentages, grouped by Windows PID.
param([int]$IntervalSeconds = 5)
$ErrorActionPreference = 'Stop'
$counters = @('\GPU Engine(*)\Utilization Percentage',
              '\GPU Process Memory(*)\Dedicated Usage',
              '\GPU Process Memory(*)\Shared Usage')
while ($true) {
    $counterErrors = @()
    Get-Counter -Counter $counters -SampleInterval $IntervalSeconds -MaxSamples 12 `
        -ErrorAction SilentlyContinue -ErrorVariable +counterErrors | ForEach-Object {
        $samples = @(
            foreach ($counter in $_.CounterSamples) {
                if ($counter.InstanceName -match 'pid_(\d+)' -and $counter.Status -eq 0 -and $counter.CookedValue -gt 0) {
                    @{
                        pid = [int]$Matches[1]
                        instance = $counter.InstanceName
                        counter = ($counter.Path -split '\\')[-1]
                        value = $counter.CookedValue
                    }
                }
            }
        )
        @{ utc = $_.Timestamp.ToUniversalTime().ToString('o'); samples = $samples } | ConvertTo-Json -Compress -Depth 4
    }
    if ($counterErrors.Count -gt 0) {
        @{ utc = [DateTimeOffset]::UtcNow.ToString('o'); error = 'GPU counter sample unavailable'; samples = @() } |
            ConvertTo-Json -Compress
        Start-Sleep -Seconds 1
    }
}

$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
foreach ($p in $procs) {
    if ($p.CommandLine -match "indexer\.py" -and $p.CommandLine -match "--watch") {
        Write-Host "Stopping old watcher PID $($p.ProcessId)"
        Stop-Process -Id $p.ProcessId -Force
    }
}
Start-Sleep -Seconds 1
Start-ScheduledTask -TaskName "CodebaseIndexWatchdog"
Start-Sleep -Seconds 8
$after = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
foreach ($p in $after) {
    if ($p.CommandLine -match "codebase-index|mcp_server\.py|indexer\.py") {
        Write-Host "Active PID $($p.ProcessId): $($p.CommandLine)"
    }
}

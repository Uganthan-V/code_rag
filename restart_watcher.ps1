$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
foreach ($p in $procs) {
    if ($p.CommandLine -match "mcp_server\.py|indexer\.py") {
        Write-Host "Stopping old PID $($p.ProcessId): $($p.CommandLine)"
        Stop-Process -Id $p.ProcessId -Force
    }
}
Start-Sleep -Seconds 1
Start-ScheduledTask -TaskName "CodebaseIndexWatchdog"
Start-Sleep -Seconds 10
$after = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
foreach ($p in $after) {
    if ($p.CommandLine -match "mcp_server\.py|indexer\.py") {
        Write-Host "Active PID $($p.ProcessId): $($p.CommandLine)"
    }
}

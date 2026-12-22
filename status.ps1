$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
foreach ($p in $procs) {
    if ($p.CommandLine -match "mcp_server|indexer") {
        Write-Host "PID $($p.ProcessId): $($p.CommandLine)"
    }
}

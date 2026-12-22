$ErrorActionPreference = "SilentlyContinue"
$Root = $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$McpHost = if ($env:MCP_HOST) { $env:MCP_HOST } else { "127.0.0.1" }
$McpPort = if ($env:MCP_PORT) { $env:MCP_PORT } else { "8765" }

# 1. Wait up to 3 minutes for Docker Desktop to become ready after boot/wake, then ensure Postgres is up
for ($i = 0; $i -lt 36; $i++) {
    docker info *> $null
    if ($LASTEXITCODE -eq 0) {
        Push-Location $Root
        docker compose up -d *> $null
        Pop-Location
        break
    }
    Start-Sleep -Seconds 5
}

# 2. Ensure FastMCP HTTP server is running
$mcpRunning = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "mcp_server\.py" -and $_.CommandLine -match "--http"
}
if (-not $mcpRunning) {
    Start-Process -FilePath $Py `
        -ArgumentList "mcp_server.py --http --host $McpHost --port $McpPort" `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "mcp_server.out.log") `
        -RedirectStandardError (Join-Path $LogDir "mcp_server.err.log")
}

# 3. Ensure live file watcher is running
$watchRunning = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "indexer\.py" -and $_.CommandLine -match "--watch"
}
if (-not $watchRunning) {
    Start-Process -FilePath $Py `
        -ArgumentList "indexer.py --watch" `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "watcher.out.log") `
        -RedirectStandardError (Join-Path $LogDir "watcher.err.log")
}

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$EnsureScript = Join-Path $Root "ensure_running.ps1"
$StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
$VbsPath = Join-Path $StartupDir "codebase-index.vbs"

$VbsContent = "CreateObject(""Wscript.Shell"").Run ""powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """"$EnsureScript"""""", 0, False"
Set-Content -Path $VbsPath -Value $VbsContent -Encoding ASCII

$action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument """$VbsPath"""
$tLogon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$tRepeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5)

Register-ScheduledTask `
    -TaskName "CodebaseIndexWatchdog" `
    -Action $action `
    -Trigger @($tLogon, $tRepeat) `
    -Settings $settings `
    -Force | Out-Null

Get-ScheduledTask -TaskName "CodebaseIndexWatchdog" | Select-Object TaskName, State

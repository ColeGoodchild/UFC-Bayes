param([string]$PythonPath='', [switch]$Docker)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path $PSScriptRoot -Parent
if (-not $PythonPath) {
    $VenvPython=Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    if (Test-Path $VenvPython) {$PythonPath=$VenvPython} else {$PythonPath=(Get-Command python).Source}
}
if (-not [Environment]::GetEnvironmentVariable('ODDS_API_KEY','User') -and -not $env:ODDS_API_KEY) {throw 'Set ODDS_API_KEY for your Windows user before scheduling.'}
# Persist only when already authorized by running this installer; never print the key.
if ($env:ODDS_API_KEY -and -not [Environment]::GetEnvironmentVariable('ODDS_API_KEY','User')) {[Environment]::SetEnvironmentVariable('ODDS_API_KEY',$env:ODDS_API_KEY,'User')}
$RefreshScript=Join-Path $PSScriptRoot 'update_dashboard.ps1'
$TaskArguments='-NoProfile -ExecutionPolicy Bypass -File "'+$RefreshScript+'" -CollectOdds -PythonPath "'+$PythonPath+'"'
if ($Docker) {$TaskArguments+=' -Docker'}
$Action=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $TaskArguments -WorkingDirectory $ProjectRoot
$Trigger=New-ScheduledTaskTrigger -Daily -At '6:00PM'
$Settings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 20)
$Principal=New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'UFC Dashboard Daily Refresh' -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Force | Out-Null
Write-Host 'Daily 6 PM refresh registered. Runs while you are signed in; no key appears in task arguments.'

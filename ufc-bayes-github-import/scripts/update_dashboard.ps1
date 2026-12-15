param([switch]$CollectOdds,[switch]$Docker,[string]$EventUrl='',[string]$PythonPath='')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path $PSScriptRoot -Parent
Set-Location $ProjectRoot
if (-not $env:ODDS_API_KEY) {$env:ODDS_API_KEY=[Environment]::GetEnvironmentVariable('ODDS_API_KEY','User')}
if (-not $PythonPath) {
    $VenvPython=Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    if (Test-Path $VenvPython) {$PythonPath=$VenvPython} else {$PythonPath=(Get-Command python).Source}
}
$PipelineArgs=@('scripts/refresh_dashboard.py')
if ($CollectOdds) {$PipelineArgs+='--collect-odds'}
if ($EventUrl) {$PipelineArgs+=@('--event-url',$EventUrl)}
$LogDir=Join-Path $ProjectRoot 'reports\refresh_logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$LogPath=Join-Path $LogDir ((Get-Date -Format 'yyyyMMdd-HHmmss')+'.log')
& $PythonPath @PipelineArgs 2>&1 | Tee-Object -FilePath $LogPath
if ($LASTEXITCODE -ne 0) {throw 'Dashboard refresh failed; existing predictions preserved.'}
if ($Docker) {
    docker compose up -d --build
    if ($LASTEXITCODE -ne 0) {throw 'Docker update failed.'}
}
Write-Host 'Refresh complete. Reload http://localhost:8000 in your browser.'

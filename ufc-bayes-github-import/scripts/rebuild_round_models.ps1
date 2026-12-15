param([switch]$Collect, [int]$StartYear=1993, [string]$PythonPath='python')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path $PSScriptRoot -Parent
Push-Location $ProjectRoot
$PreviousPythonPath=$env:PYTHONPATH
try {
    $env:PYTHONPATH=Join-Path $ProjectRoot 'src'
    if ($Collect) {
        & $PythonPath scripts/collect_detailed_ufcstats.py --browser --start-year $StartYear
        if ($LASTEXITCODE -ne 0) {throw 'Collection incomplete; checkpoints saved. Resume collection, or rerun without -Collect to import available checkpoints.'}
    }
    foreach ($Script in @('import_detailed_rounds.py','finalize_detailed_round_exports.py','research_detailed_rounds.py','research_detailed_forest.py')) {
        & $PythonPath (Join-Path 'scripts' $Script)
        if ($LASTEXITCODE -ne 0) {throw ('Failed: '+$Script+'. Later stages were not run.')}
    }
    $MainConfig=Join-Path $ProjectRoot 'models\dashboard_main.json'
    if (Test-Path $MainConfig) {
        $MainModel=Get-Content $MainConfig -Raw | ConvertFrom-Json
        if ($MainModel.model_name -eq 'pooled_breakdown_logistic') {
            & $PythonPath scripts/promote_dashboard_model.py
            if ($LASTEXITCODE -ne 0) {throw 'Failed to refresh the user-selected main model.'}
        }
    }
    Write-Host 'Detailed CSVs and logistic/random forest research models rebuilt. Frozen dashboard predictions preserved.'
} finally {
    $env:PYTHONPATH=$PreviousPythonPath
    Pop-Location
}

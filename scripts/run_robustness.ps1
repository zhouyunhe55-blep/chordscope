param(
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunName = 'guitarset-pilot',
    [ValidateRange(1,6)][int]$PerGroup = 2,
    [ValidateRange(4,60)][int]$Seconds = 24,
    [ValidateRange(1,1000)][int]$Epochs = 25,
    [switch]$Download,
    [string]$Proxy = ''
)
$ErrorActionPreference = 'Stop'
$robustRoot = Split-Path $PSScriptRoot -Parent
$robustPython = Join-Path $robustRoot '.venv\python.exe'
if (!(Test-Path -LiteralPath $robustPython)) { throw 'Install the project .venv first.' }
function Invoke-RobustPython {
    param([string[]]$Arguments)
    & $robustPython @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Robustness step failed: $Arguments" }
}
Push-Location $robustRoot
try {
    if ($Download) {
        $robustDownloadArgs = @('scripts/download_robustness_data.py')
        if ($Proxy) { $robustDownloadArgs += @('--proxy', $Proxy) }
        Invoke-RobustPython -Arguments $robustDownloadArgs
    }
    $robustRun = "runs/robustness/$RunName"
    Invoke-RobustPython -Arguments @('scripts/verify_robustness_native.py')
    Invoke-RobustPython -Arguments @('-m','training.robustness.prepare','--output',"$robustRun/data",'--per-group',"$PerGroup",'--seconds',"$Seconds")
    Invoke-RobustPython -Arguments @('-m','training.robustness.cache','--manifest',"$robustRun/data/manifest.jsonl",'--output',"$robustRun/cache")
    foreach ($robustMethod in @('T1','T2','F1','F2','Full')) {
        $robustTrainArgs = @('-m','training.robustness.train','--manifest',"$robustRun/cache/manifest.jsonl",'--output',"$robustRun/models",'--method',$robustMethod,'--epochs',"$Epochs",'--clean-anchor-weight','1.0')
        if ($robustMethod -eq 'Full') { $robustTrainArgs += @('--head',"$robustRun/models/T2.pt") }
        Invoke-RobustPython -Arguments $robustTrainArgs
    }
    Invoke-RobustPython -Arguments @('-m','evaluation.robustness.run','--manifest',"$robustRun/cache/manifest.jsonl",'--models',"$robustRun/models",'--output',"$robustRun/report.json")
    Write-Output "Experiment complete: $robustRoot/$robustRun/report.json"
} finally {
    Pop-Location
}

param([string]$Proxy = '')
$ErrorActionPreference = 'Stop'
$s2Root = Split-Path $PSScriptRoot -Parent
$s2BasePython = Join-Path $s2Root '.venv\python.exe'
$s2Python = Join-Path $s2Root '.envs\sheetsage2\Scripts\python.exe'
function Invoke-S2Step {
    param([string]$Python, [string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "SheetSage2 setup step failed: $Arguments" }
}
Push-Location $s2Root
try {
    Invoke-S2Step -Python $s2BasePython -Arguments @('-m','venv','--system-site-packages','.envs/sheetsage2')
    $s2PipArgs = @('-m','pip','install','-r','training/requirements-sheetsage2-compat.txt')
    if ($Proxy) { $s2PipArgs += @('--proxy',$Proxy) }
    Invoke-S2Step -Python $s2Python -Arguments $s2PipArgs
    Invoke-S2Step -Python $s2Python -Arguments @('-m','pip','check')
    $s2DownloadArgs = @('scripts/setup_sheetsage2.py')
    if ($Proxy) { $s2DownloadArgs += @('--proxy',$Proxy) }
    Invoke-S2Step -Python $s2BasePython -Arguments $s2DownloadArgs
    Write-Output 'Pinned SheetSage2 snapshots and isolated compatibility environment are ready.'
} finally {
    Pop-Location
}

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\python.exe'
if (!(Test-Path $python)) { throw 'Create the project Conda .venv first; see docs/WINDOWS_LOCAL.md' }
$node = (Get-Command node -ErrorAction Stop).Source
& $python (Join-Path $PSScriptRoot 'scripts\dev_launcher.py') --root $PSScriptRoot --node $node
exit $LASTEXITCODE

param([ValidateSet("Test","Pilot","All")][string]$Mode="Test")
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
if ($Mode -ne "Test") { throw "v1.2 qualification component only; campaign not implemented." }
$Python = Join-Path $PSScriptRoot ".venv_qfort\Scripts\python.exe"
if (!(Test-Path $Python)) { throw "Missing QFORT virtual environment" }
& $Python -m pytest tests/test_v12_qualification.py -q
if ($LASTEXITCODE -ne 0) { throw "Qualification tests failed" }
Write-Host "v1.2 preliminary qualification tests passed. Full campaign remains unavailable."

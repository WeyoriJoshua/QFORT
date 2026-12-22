param(
    [ValidateSet("Test","Pilot")][string]$Mode="Test",
    [string]$Workspace="K:\QFORT_v08",
    [string]$CsvDir="E:\PHD\CYBERSECURITY\QFORT\data\CSV",
    [string]$Cache="K:\QFORT_v07\cache"
)
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$Python=Join-Path $PSScriptRoot ".venv_qfort\Scripts\python.exe"
if (!(Test-Path $Python)) { throw "QFORT virtual environment missing" }
function Invoke-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed: $LASTEXITCODE" }
}
$Tests=@(Get-ChildItem tests/test_v08*.py | ForEach-Object {$_.FullName})
Invoke-Python -m pytest -q @Tests
if ($Mode -eq "Test") { return }
New-Item -ItemType Directory -Force $Workspace | Out-Null
Invoke-Python -m qfort.v08.launch --dataset nf_bot_v2 --out (Join-Path $Workspace "pilot_bot")
Invoke-Python -m qfort.v08.launch --dataset ciciot2023 --csv-dir $CsvDir --cache $Cache --out (Join-Path $Workspace "pilot_cic")

param(
 [ValidateSet("Test","Pilot","Full")][string]$Mode="Test",
 [string]$Workspace="K:\QFORT_v09",
 [string]$CsvDir="E:\PHD\CYBERSECURITY\QFORT\data\CSV",
 [string]$Cache="K:\QFORT_v07\cache"
)
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$Python=Join-Path $PSScriptRoot ".venv_qfort\Scripts\python.exe"
function Invoke-Python {
 & $Python @args
 if ($LASTEXITCODE -ne 0) { throw "Python failed: $LASTEXITCODE" }
}
Invoke-Python -m pytest -q tests/test_v09_learnability.py
if ($Mode -eq "Test") { return }
New-Item -ItemType Directory -Force $Workspace | Out-Null
$RunMode=$Mode.ToLowerInvariant()
if ($Mode -eq "Full") {
 foreach ($Name in @("bot","cic")) {
  if (!(Test-Path (Join-Path $Workspace ("pilot_"+$Name+"\sha256.json")))) { throw "Complete pilot first" }
 }
}
Invoke-Python -m qfort.v09.launch --dataset nf_bot_v2 --mode $RunMode --out (Join-Path $Workspace ($RunMode+"_bot"))
Invoke-Python -m qfort.v09.launch --dataset ciciot2023 --mode $RunMode --csv-dir $CsvDir --cache $Cache --out (Join-Path $Workspace ($RunMode+"_cic"))

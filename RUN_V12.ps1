param(
 [ValidateSet("Test","Pilot","All")][string]$Mode="Test",
 [string]$Workspace="K:\QFORT_v12",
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
Invoke-Python -m pytest -q tests/test_v12_qualification.py tests/test_v12_algorithms.py tests/test_v12_clean.py tests/test_v11.py tests/test_v10.py tests/test_v09_evidence.py
if ($Mode -eq "Test") { return }
Write-Host "Running v1.2 clean controls only; not the complete baseline campaign."
New-Item -ItemType Directory -Force $Workspace | Out-Null
$Drive=(Get-Item $Workspace).PSDrive
if ($Drive.Free -lt 20GB) { throw "At least 20 GiB free required; actual use may exceed estimate" }
foreach ($RunMode in @("pilot","full")) {
 if ($Mode -eq "Pilot" -and $RunMode -eq "full") { break }
 Invoke-Python -m qfort.v12.launch --dataset nf_bot_v2 --mode $RunMode --out (Join-Path $Workspace ($RunMode+"_bot"))
 Invoke-Python -m qfort.v12.launch --dataset ciciot2023 --mode $RunMode --csv-dir $CsvDir --cache $Cache --out (Join-Path $Workspace ($RunMode+"_cic"))
}
if ($Mode -eq "All") {
 foreach ($Name in @("bot","cic")) {
  $Out=Join-Path $Workspace ("aggregate_"+$Name)
  Invoke-Python -m qfort.v12.export --run (Join-Path $Workspace ("full_"+$Name)) --out $Out
  Compress-Archive -Path (Join-Path $Out "*") -DestinationPath (Join-Path $Workspace ("QFORT_v12_"+$Name+"_Aggregate.zip")) -Force
 }
}

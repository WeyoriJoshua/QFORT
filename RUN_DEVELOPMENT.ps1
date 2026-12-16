param(
    [string]$Dataset = "nf_unsw_v2",
    [switch]$Quantum,
    [switch]$SmokeOnly
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed: $LASTEXITCODE" }
}
if (-not (Test-Path ".venv_qfort\Scripts\python.exe")) {
    Invoke-Checked "py" @("-3.11","-m","venv",".venv_qfort")
}
$Python = ".\.venv_qfort\Scripts\python.exe"
$Req = if ($Quantum) {"requirements-quantum.txt"} else {"requirements.txt"}
Invoke-Checked $Python @("-m","pip","install","-r",$Req)
Invoke-Checked $Python @("-m","pytest","-q")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$Models = if ($Quantum) {"mlp,periodic,quantum"} else {"mlp,periodic"}
Invoke-Checked $Python @("-m","qfort.run","--synthetic","--profile","smoke","--models",$Models,"--out","results/smoke_$Stamp")
if (-not $SmokeOnly) {
    Invoke-Checked $Python @("-m","qfort.data","verify","--dataset",$Dataset)
    Invoke-Checked $Python @("-m","qfort.run","--dataset",$Dataset,"--profile","development","--models",$Models,"--out","results/${Dataset}_$Stamp")
}

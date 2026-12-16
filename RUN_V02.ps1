param(
    [string]$Dataset = "nf_unsw_v2",
    [string]$ResumePath = "",
    [switch]$SmokeOnly
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Python = ".\.venv_qfort\Scripts\python.exe"
function Run-Checked {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed: $LASTEXITCODE" }
}
if (-not (Test-Path $Python)) { throw "Create the dedicated .venv_qfort environment first." }
Run-Checked @("-m","pip","install","-r","requirements-quantum.txt")
Run-Checked @("-m","pytest","-q")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
if (-not $ResumePath) {
    Run-Checked @("-m","qfort.v02.runner","--synthetic","--profile","smoke","--out","results/v02_smoke_$Stamp")
}
if ($SmokeOnly) { return }
$Out = if ($ResumePath) { $ResumePath } else { "results/v02_${Dataset}_$Stamp" }
$ArgsList = @("-m","qfort.v02.runner","--dataset",$Dataset,"--profile","development","--out",$Out)
if ($ResumePath) { $ArgsList += "--resume" }
Run-Checked $ArgsList
$Bundle = "v02_${Dataset}_$Stamp"
Run-Checked @("-m","qfort.v02.publish","--run",$Out,"--name",$Bundle)
$ArtifactDir = Join-Path $PSScriptRoot "artifacts"
New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
$Zip = Join-Path $ArtifactDir "QFORT_$Bundle.zip"
Compress-Archive -LiteralPath (Resolve-Path $Out).Path -DestinationPath $Zip -CompressionLevel Optimal
$Hash = Get-FileHash -LiteralPath $Zip -Algorithm SHA256
"$($Hash.Hash.ToLowerInvariant())  $(Split-Path $Zip -Leaf)" | Set-Content "$Zip.sha256" -Encoding ASCII
Write-Host "Full archive: $Zip"
Write-Host "Review and commit ONLY published_results/$Bundle"

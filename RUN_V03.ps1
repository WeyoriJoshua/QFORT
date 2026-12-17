param(
    [string[]]$Datasets = @("nf_unsw_v2"),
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
if (-not (Test-Path $Python)) { throw "Dedicated .venv_qfort environment not found." }
if ($ResumePath -and $Datasets.Count -ne 1) { throw "Resume requires exactly one dataset." }
if ($SmokeOnly -and $ResumePath) { throw "SmokeOnly and ResumePath are mutually exclusive." }
Run-Checked @("-m","pip","install","-r","requirements-quantum.txt")
Run-Checked @("-m","pytest","-q")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
# Always gate real runs with the synthetic campaign unless resuming a previously
# qualified run. No real-data run starts if dependencies/tests/smoke fail.
if (-not $ResumePath) {
    Run-Checked @("-m","qfort.v03.runner","--synthetic","--profile","smoke","--out","results/v03_smoke_$Stamp")
}
if ($SmokeOnly) { return }
# Verify every requested dataset before running any development campaign.
foreach ($Dataset in $Datasets) {
    Run-Checked @("-m","qfort.data","verify","--dataset",$Dataset)
}
foreach ($Dataset in $Datasets) {
    $Out = if ($ResumePath) { $ResumePath } else { "results/v03_${Dataset}_$Stamp" }
    $Arguments = @("-m","qfort.v03.runner","--dataset",$Dataset,"--profile","development","--out",$Out)
    if ($ResumePath) { $Arguments += "--resume" }
    Run-Checked $Arguments
    $Bundle = "v03_${Dataset}_$Stamp"
    Run-Checked @("-m","qfort.v03.publish","--run",$Out,"--name",$Bundle)
    $ArtifactDir = Join-Path $PSScriptRoot "artifacts"
    New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
    $Zip = Join-Path $ArtifactDir "QFORT_$Bundle.zip"
    Compress-Archive -LiteralPath (Resolve-Path $Out).Path -DestinationPath $Zip -CompressionLevel Optimal
    $Hash = Get-FileHash -LiteralPath $Zip -Algorithm SHA256
    "$($Hash.Hash.ToLowerInvariant())  $(Split-Path $Zip -Leaf)" | Set-Content "$Zip.sha256" -Encoding ASCII
    Write-Host "Archive: $Zip"
    Write-Host "Review and commit ONLY published_results/$Bundle"
}

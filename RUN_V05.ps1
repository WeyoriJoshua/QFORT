param(
    [ValidateSet("nf_ton_v2","nf_cic_v2")]
    [string[]]$Datasets = @("nf_ton_v2","nf_cic_v2"),
    [string]$TonCsv = "",
    [string]$CicCsv = "",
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
if ($Datasets.Count -eq 0 -or @($Datasets | Select-Object -Unique).Count -ne $Datasets.Count) { throw "Choose distinct datasets." }
if ($ResumePath -and $Datasets.Count -ne 1) { throw "Resume requires exactly one dataset." }
if ($SmokeOnly -and $ResumePath) { throw "SmokeOnly and ResumePath are mutually exclusive." }
Run-Checked @("-m","pip","install","-r","requirements-quantum.txt")
Run-Checked @("-m","pytest","-q")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
if (-not $ResumePath) {
    Run-Checked @("-m","qfort.v05.runner","--synthetic","--out","results/v05_smoke_$Stamp")
    Run-Checked @("-m","qfort.v05.audit","--run","results/v05_smoke_$Stamp")
}
if ($SmokeOnly) { return }
$Sources = @{
    nf_ton_v2 = @{ Csv=$TonCsv; Url="https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5" }
    nf_cic_v2 = @{ Csv=$CicCsv; Url="https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848" }
}
foreach ($Dataset in $Datasets) {
    $Source = $Sources[$Dataset]
    if (-not (Test-Path "data/raw/$Dataset/manifest.json")) {
        if (-not $Source.Csv -or -not (Test-Path -LiteralPath $Source.Csv -PathType Leaf)) {
            throw "Download and extract $Dataset from $($Source.Url), then supply the CSV path via -TonCsv or -CicCsv."
        }
        Run-Checked @("-m","qfort.data","import","--dataset",$Dataset,"--file",$Source.Csv)
    }
    Run-Checked @("-m","qfort.v05.data","--dataset",$Dataset)
}
foreach ($Dataset in $Datasets) {
    $Out = if ($ResumePath) { $ResumePath } else { "results/v05_${Dataset}_$Stamp" }
    $Arguments = @("-m","qfort.v05.runner","--dataset",$Dataset,"--out",$Out)
    if ($ResumePath) { $Arguments += "--resume" }
    Run-Checked $Arguments
    $Bundle = "v05_${Dataset}_$Stamp"
    Run-Checked @("-m","qfort.v05.publish","--run",$Out,"--name",$Bundle)
    $ArtifactDir = Join-Path $PSScriptRoot "artifacts"
    New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
    $Zip = Join-Path $ArtifactDir "QFORT_$Bundle.zip"
    Compress-Archive -LiteralPath (Resolve-Path $Out).Path -DestinationPath $Zip -CompressionLevel Optimal
    $Hash = Get-FileHash -LiteralPath $Zip -Algorithm SHA256
    "$($Hash.Hash.ToLowerInvariant())  $(Split-Path $Zip -Leaf)" | Set-Content "$Zip.sha256" -Encoding ASCII
    Write-Host "Archive: $Zip"
    Write-Host "Review and commit ONLY published_results/$Bundle"
}

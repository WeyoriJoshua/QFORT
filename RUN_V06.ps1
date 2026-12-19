param(
    [string]$BotCsv = "",
    [string]$BotSha256 = "",
    [string]$ResumePath = "",
    [switch]$SmokeOnly
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Python = ".\.venv_qfort\Scripts\python.exe"
function Run-Checked {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE): $Arguments" }
}
if (-not (Test-Path $Python)) { throw "Dedicated .venv_qfort environment not found." }
if ($SmokeOnly -and $ResumePath) { throw "SmokeOnly and ResumePath are mutually exclusive." }
if ((git status --porcelain --untracked-files=no)) { throw "Commit tracked changes before running." }
if ($LASTEXITCODE -ne 0) { throw "Git status failed." }
$Dataset = "nf_bot_v2"
$Source = "https://rdm.uq.edu.au/files/b97fa3c0-ef9c-11ed-8007-832d3bc76ba8"
$RawManifest = "data/raw/$Dataset/manifest.json"
if (-not $SmokeOnly -and -not (Test-Path $RawManifest)) {
    if (-not $BotCsv -or -not (Test-Path -LiteralPath $BotCsv -PathType Leaf)) {
        throw "Download from $Source, extract the NF-BoT-IoT-v2 CSV and pass -BotCsv with its full path."
    }
}
Run-Checked @("-m","pip","install","-r","requirements-quantum.txt")
Run-Checked @("-m","pytest","-q")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
if (-not $ResumePath) {
    $Smoke = "results/v06_smoke_$Stamp"
    Run-Checked @("-m","qfort.v06.runner","--synthetic","--out",$Smoke)
    Run-Checked @("-m","qfort.v06.audit","--run",$Smoke,"--out","results/v06_smoke_audit_$Stamp")
}
if ($SmokeOnly) { return }
if (-not (Test-Path $RawManifest)) {
    $Import = @("-m","qfort.data","import","--dataset",$Dataset,"--file",$BotCsv)
    if ($BotSha256) { $Import += @("--sha256",$BotSha256) }
    Run-Checked $Import
}
Run-Checked @("-m","qfort.data","verify","--dataset",$Dataset)
if ($BotSha256) {
    $Actual = (Get-FileHash -LiteralPath "data/raw/$Dataset/NF-BoT-IoT-v2.csv" -Algorithm SHA256).Hash
    if ($Actual.ToLowerInvariant() -ne $BotSha256.ToLowerInvariant()) { throw "Imported CSV checksum mismatch." }
}
$Out = if ($ResumePath) { $ResumePath } else { "results/v06_${Dataset}_$Stamp" }
$Arguments = @("-m","qfort.v06.runner","--dataset",$Dataset,"--out",$Out)
if ($ResumePath) { $Arguments += "--resume" }
Run-Checked $Arguments
$Bundle = Split-Path -Leaf $Out
Run-Checked @("-m","qfort.v06.publish","--run",$Out,"--name",$Bundle)
$ArtifactDir = Join-Path $PSScriptRoot "artifacts"
New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
$Zip = Join-Path $ArtifactDir "QFORT_$Bundle.zip"
Compress-Archive -LiteralPath (Resolve-Path $Out).Path -DestinationPath $Zip -CompressionLevel Optimal -Force
Run-Checked @("-m","zipfile","-t",$Zip)
$Hash = Get-FileHash -LiteralPath $Zip -Algorithm SHA256
"$($Hash.Hash.ToLowerInvariant())  $(Split-Path $Zip -Leaf)" | Set-Content "$Zip.sha256" -Encoding ASCII
Write-Host "Local full archive: $Zip"
Write-Host "Review and commit ONLY published_results/$Bundle (no raw CSVs, ZIPs or NPZs)."

param(
    [string]$CsvDir = "",
    [string]$Workspace = "K:\QFORT_v07",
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
if (-not (Test-Path $Python -PathType Leaf)) { throw "Dedicated .venv_qfort not found." }
if ((git status --porcelain --untracked-files=no)) { throw "Commit tracked changes before starting." }
if ($LASTEXITCODE -ne 0) { throw "Git status failed." }
if ($SmokeOnly -and $ResumePath) { throw "SmokeOnly and ResumePath cannot be combined." }
if (-not $SmokeOnly -and (-not $CsvDir -or -not (Test-Path -LiteralPath $CsvDir -PathType Container))) {
    throw "Extract the official CICIoT2023 CSV shards from https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/ and pass -CsvDir."
}
if (-not $SmokeOnly) {
    $CsvDir = (Resolve-Path -LiteralPath $CsvDir).Path
    $Files = @(Get-ChildItem -LiteralPath $CsvDir -Filter "*.csv" -File -Recurse)
    if ($Files.Count -ne 169) { throw "Expected 169 original CSV shards; found $($Files.Count). Point -CsvDir at the extracted CSV directory only." }
}
New-Item -ItemType Directory -Force -Path $Workspace | Out-Null
$Workspace = (Resolve-Path -LiteralPath $Workspace).Path
$Drive = Get-PSDrive -Name ([IO.Path]::GetPathRoot($Workspace).Substring(0,1))
Write-Host "Workspace free space: $([math]::Round($Drive.Free / 1GB,2)) GiB"
if (-not $SmokeOnly -and $Drive.Free -lt 20GB) { throw "At least 20 GiB free workspace recommended/required by this launcher; no source data is copied." }
# Do not upgrade the frozen existing environment; check exact package versions.
Run-Checked @("-c","import sys,importlib.metadata as m; assert sys.version_info[:2]==(3,11); expected={'numpy':'1.26.4','pandas':'2.2.3','scikit-learn':'1.5.2','torch':'2.5.1','pennylane':'0.40.0','autoray':'0.6.12','pytest':'8.3.4'}; actual={p:m.version(p) for p in expected}; print(actual); assert all(actual[p].split('+')[0]==v for p,v in expected.items()), 'Use requirements-quantum.txt frozen versions'")
Run-Checked @("-m","pytest","-q")
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
if (-not $ResumePath) {
    $Smoke = Join-Path $Workspace "smoke_$Stamp"
    Run-Checked @("-m","qfort.v07.runner","--synthetic","--out",$Smoke)
    Run-Checked @("-m","qfort.v07.audit","--run",$Smoke)
}
if ($SmokeOnly) { return }
$Out = if ($ResumePath) { $ResumePath } else { Join-Path $Workspace "v07_ciciot2023_$Stamp" }
$Cache = Join-Path $Workspace "cache"
$Arguments = @("-m","qfort.v07.runner","--csv-dir",$CsvDir,"--out",$Out,"--cache",$Cache)
if ($ResumePath) { $Arguments += "--resume" }
Run-Checked $Arguments
$Publish = Join-Path $Workspace ("QFORT_v07_aggregate_" + (Split-Path -Leaf $Out))
if (-not (Test-Path $Publish)) {
    Run-Checked @("-m","qfort.v07.audit","--run",$Out,"--publish",$Publish)
} else {
    throw "Aggregate folder exists; review the existing verified files rather than overwriting."
}
Write-Host "Full private run: $Out"
Write-Host "Share aggregate archive: $Publish.zip"
Write-Host "Do not publish raw CSVs, caches, predictions or group membership arrays."

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Python = ".\.venv_qfort\Scripts\python.exe"
if (!(Test-Path $Python)) { throw "Missing QFORT environment" }
& $Python -m pytest -q tests/test_v08_diagnostics.py tests/test_v08_design.py tests/test_v08_integration_primitives.py tests/test_v08_smoke.py
if ($LASTEXITCODE -ne 0) { throw "v0.8 tests failed" }
& $Python -m qfort.v08.smoke
if ($LASTEXITCODE -ne 0) { throw "v0.8 synthetic integration failed" }

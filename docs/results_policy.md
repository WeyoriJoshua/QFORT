# Results release policy

The development pipeline writes immutable-by-convention run directories (no overwrite) and a SHA-256 inventory. A checksum detects byte changes, not scientific validity or trusted origin. Use:

    python -m qfort.publish --run results/unsw_dev --name unsw_dev_v01
    git add -- published_results/unsw_dev_v01
    git diff --cached --stat
    git commit -m "Archive verified development results"
    git push origin main

Review the staged files before committing. Never include raw data, credentials, signed download URLs or unreviewed model weights. Do not publish local smoke-test values as evidence of intrusion detection effectiveness. All v0.1 outputs carry publication_eligible=false. The staging utility verifies every file listed in the completed run inventory and excludes private partition memberships by default; the reproducibility manifest retains their digests. Full benchmark releases require reviewed partition specifications and deterministic source-linked identifiers.

CI runs synthetic checks and uploads their output as a workflow artifact; no automatic commits from CI. Real-data results are generated on a suitably provisioned research machine, then staged and pushed by the researcher. This avoids accidentally publishing unfinished results or raw datasets.

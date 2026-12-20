# Q-FORT clean-environment training reproduction (locked workflow)

**Status:** reproduction procedure prepared; full independent retraining is not yet executed. This utility changes neither frozen experiment commit nor the scientific gate. The original publication eligibility remains false.

## Full campaign (one command)

From the original clone on Windows with the original Python 3.11.9 environment active:

```powershell
Set-Location "E:\PHD\CYBERSECURITY\QFORT"
git pull --ff-only origin main
python tools/run_independent_reproduction.py --workspace "E:\PHD\CYBERSECURITY\QFORT_independent"
```

The workspace must not already exist for a new run. Use a separate operator or machine if feasible; execution by the same researcher on the same computer establishes a clean-environment replay but not an independent third-party replication. Python 3.11.9 and Git must be installed; allow internet for the clone and dependency installation. The script then trains offline from the three CSVs, on CPU, using a newly created environment. It does not modify the original checkout or train against public results.

Default scope: CIC (500 runs), ToN (500), BoT (900), totaling 1,900 named cells / 47,500 rounds. All five training seeds, architectures, methods, scenarios and exact outer splits are retained. This is one consolidated campaign, not a series of small experiments. Recorded original per-cell durations sum to about 24.37 hours across the three corpora, including irregular long cells; this is **not** a wall-clock prediction. Expect additional data import/grouping, installation, test, smoke, scoring and archive/verification time. Use a connected power supply, sufficient disk space, and avoid system sleep. The CPU build is deliberate; using a CUDA build would depart from the recorded experiment.

Original CSVs are found first in `data/raw/<dataset>/` or recursively under `data/`; originals are accepted only if SHA-256 matches the recorded local source fingerprint. Original ZIPs are found under `artifacts/`, including filenames with upload-prefix variations. If needed specify exact `--cic-csv`, `--ton-csv`, `--bot-csv` and `--archive-dir`. Official data links are included in the launcher and `data/sources.json`. A fingerprint is the original experiment's locally observed digest, not independently authenticated publisher provenance. The exact original archives have SHA-256 in `published_results/v06_audit_20261220/integrity.json`. No checksum bypass is allowed.

The default storage mode requires conservative free space of twice the total input CSV size plus 12 GiB at launch. It copies original CSVs into frozen worktrees, builds fresh caches, and preserves full local run results and baseline extraction. Do not remove original artifacts to make space.

### Storage-efficient full campaign

For disks that cannot hold all three redundant raw copies together, launch with:

```powershell
Set-Location "E:\PHD\CYBERSECURITY\QFORT"
git pull --ff-only origin main
$Workspace = Join-Path $env:USERPROFILE "QFORT_independent"
python tools/run_independent_reproduction.py --workspace "$Workspace" --storage-efficient
```

Use a new workspace on a drive with sufficient free space and a filesystem supporting large files. The initial planning allowance is **twice the largest single source CSV plus 12 GiB** (not twice the sum of all three). The launcher checks available space again before every dataset, accounting for storage already used by the environment and retained outputs. This is still conservative planning, not a proof that sufficient capacity will remain during every disk operation. If a later check fails, free safe space on the workspace drive before resuming. Keep adequate free space for the operating system and do not disconnect an external drive in use.

The training code, datasets, frozen commits, environment tests, audits, 1,900 cells, 47,500 rounds and numerical comparison criteria are unchanged. In storage-efficient mode, the frozen importer stages one ordinary verified CSV copy. After the corresponding complete sealed run, audit and numerical comparison (including a recorded discrepancy if present), the launcher writes a completion record and releases **only that redundant copy**. It checks the workspace path, refuses links and mismatched fingerprints, and checks the original source fingerprint again before releasing the copy. The original CSVs and ZIPs, fresh grouped caches, import manifests, training results, baseline extractions, score audits and aggregate comparisons remain intact. Storage strategy is recorded in the reproduction provenance.

If interrupted, use the exact same workspace and mode:

```powershell
python tools/run_independent_reproduction.py --workspace "$Workspace" --storage-efficient --resume
```

The resume path revalidates previously completed dataset records, sealed candidate outputs and baselines, and reruns their audit and numerical comparison without restaging or retraining completed datasets. Unfinished datasets resume through the original frozen runner. A new launcher version changes the launcher hash; do not switch modes or update the launcher mid-run. Storage-control tests (including mocked pipeline interruption/resume and refusal to delete an original/hardlink or mismatched copy) validate orchestration, not real training or actual Windows disk demand.

To resume an interrupted experiment with preserved environment, inputs and worktrees:

```powershell
python tools/run_independent_reproduction.py --workspace "E:\PHD\CYBERSECURITY\QFORT_independent" --resume
```

If the intended scope is only the 900-cell locked source, use `--mode bot` consistently in both launch and resume; report it as partial reproduction. Do not use a different mode during resume. If cloning or environment setup was interrupted, resolve the incomplete setup before retrying; do not delete full run archives. Always review any discrepancy before deciding on additional experiments.

## Frozen code and comparison criteria

Training worktrees are detached at v0.5 `5504349ae794cb09cc22cbc8d21a1f4ff31efa7c` and v0.6 `160dbdf133bc22e835bcfd491d6be6b20d980141`. The public comparison/launcher code is separate. The exact recorded core packages are Python 3.11.9, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, torch 2.5.1+cpu, PennyLane 0.40.0 plus autoray 0.6.12 pinned in requirements. The original full transitive pip freeze was not present, so the fresh freeze and any discrepancies must be preserved. The clean install is checked against the recorded core versions, and the frozen test suites and version-specific synthetic smoke/audit run first. Smoke runs are never scientific evidence.

The new run is sealed and its archived scores and round diagnostics audited using the original version-specific implementation. The comparator verifies **both** SHA inventories, complete Cartesian matrices, configuration, observed source hash, class accounting, role fingerprints and actual selected membership arrays, feature scaler, client allocation, fault and reference design, tuning choices, selected rounds, archived score arrays, discrete class predictions and strict calibration/test alert decisions. It compares round trajectories and all non-timing metric-table fields, counts joint gate/FPR compliance changes, and verifies matched cell and seed directions using a fixed 1e-8 numerical indifference interval. It reports numerical discrepancies rather than deleting cells or retuning.

The primary rates (flow-weighted macro F1, MCC, rare recall, realized FPR/TPR/rare recall at both targets) have absolute tolerance 1e-8 and relative tolerance 1e-10. Count/mass or reconstructed detailed metrics have 1e-5 / 1e-10. Float scores and trajectory fields have 1e-5 / 1e-6. Membership IDs, discrete decisions, specific categorical fields, per-cell gate status, tuning choice, and selected round must agree exactly. Population weights and scaler fields have 1e-8 / 1e-10. These are conservative numerical-agreement criteria fixed before new training, not effect-size thresholds for scientific acceptance. Output timing is excluded, not hidden. A discrepancy is an audit result, not a signal to loosen tolerance after the fact. Whole-run NPZ byte equality is not required; array data are compared. The comparator intentionally omits old optional v0.4 cache provenance, import timestamp, and environment platform differences from equality criteria while recording platforms.

The archived-reference fixture comparison was exercised on all three full result sets using separately located copies of the original archives, solely to validate the comparison code. This is **not** independent training or evidence of numerical replay. The launcher requires the real original CSV files; it cannot create a substitute dataset.

## Publication boundary

The final aggregate-only ZIP is:

`<workspace>/QFORT_independent_aggregate_evidence.zip`

It includes `reproduction_verdict.json`, `pip_freeze.txt`, preflight certificates, and each corpus's `comparison.json`, `method_comparison.csv`, `matched_primary_metrics.csv`, and `discrepancy_examples.csv`. The latter lists the field and aggregate differences, never individual raw flows, membership values or scores. Full outputs and logs remain private in the sibling workspace. Report exact coverage, operator/machine relationship, core/transitive dependency differences, and maximum differences. Even a numeric PASS does not imply deployability, quantum advantage, new acquisition independence, or automatic manuscript eligibility. Commit only reviewed aggregate evidence after the actual execution.

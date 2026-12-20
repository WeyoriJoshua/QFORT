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

The script requires conservative free space of twice the input CSV size plus 12 GiB at launch. It copies original CSVs into frozen worktrees, builds fresh caches, and preserves full local run results and baseline extraction. If a disk has insufficient space use a larger drive for the reproduction workspace. Do not remove original artifacts to make space.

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

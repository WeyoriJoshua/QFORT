# Q-FORT full clean-environment training replay (21 December 2026)

**Result: PASS_NUMERICAL_REPRODUCTION; aggregate evidence review: PASS.**

This directory preserves all 16 UTF-8 text members of the researcher-supplied
`QFORT_independent_aggregate_evidence.zip`. The supplied archive SHA-256 is
`46a711c695bbfdb0a7aaebc38b76c595751f3ce4cf86c35f624a23cda062e918`.
Use `archive_members_sha256.json` to validate the byte-identical members.
The review JSON and README are additional files, not members of the original ZIP.

## Results

| Dataset | Cells | Rounds | Primary metric pairs independently rechecked | Comparator-reported checks | Failures | Maximum primary difference |
|---|---:|---:|---:|---:|---:|---:|
| NF-CSE-CIC-IDS2018-v2 | 500 | 12,500 | 4,500 | 61,810,010 | 0 | 0 |
| NF-ToN-IoT-v2 | 500 | 12,500 | 4,500 | 56,774,889 | 0 | 0 |
| NF-BoT-IoT-v2 | 900 | 22,500 | 8,100 | 54,829,135 | 0 | 0 |
| Total | 1,900 | 47,500 | 17,100 | 173,414,034 | 0 | 0 |

The reported comparison includes 84,815,600 saved prediction-array elements,
76,521,200 strict alert decisions, 1,900 selected checkpoint decisions, 28,800
paired cell contrast directions, 1,440 paired seed contrast directions, and
5,700 operating decisions. These are comparison operations on dependent
experimental data, not independent samples or statistical tests. All reported
maximum absolute differences are zero and all discrepancy-example files are empty.
The sealed baseline and replay inventories each cover 4,070 files in total.

The aggregate review rechecked the exact Cartesian design and all nine
primary metrics per cell against the three original ZIP archives, authenticated
by the previously recorded local SHA-256 fingerprints. All three literal
numeric values (original archived metrics, reported original and reported replay)
match exactly for each cell. Method means were re-summed, with maximum
cross-Python summation round-off 5.56e-16 (NOT a retraining discrepancy).
A deliberately altered temporary F1 fixture was rejected by the review script.
The original evidence ZIP was not modified.

The frozen core environment agrees (Windows, Python 3.11.9, CPU PyTorch
2.5.1+cpu, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, PennyLane 0.40.0).
Both versioned test/smoke markers report PASS; they are preflight software tests,
not experimental observations. `pip_freeze.txt` records the fresh resolved
dependencies; the complete original transitive freeze was unavailable.
The two frozen training commits are 5504349ae794cb09cc22cbc8d21a1f4ff31efa7c
and 160dbdf133bc22e835bcfd491d6be6b20d980141. The launcher and comparator
fingerprints match the code at repository commit
958d54a7a4123b064751d2a67fcf356d8c7520f6.

## Scope and limitations

The researcher executed the fresh-environment replay; the aggregate archive is
not itself a third-party replication. The reviewer had the original sealed
archives and aggregate replay results, not the raw CSVs, private new run outputs,
score arrays, trajectories or full training logs. Accordingly, the numerical
predictions/trajectory/seal checks beyond the independent metric-table
cross-check are **reported** by the local launcher/comparator; they were not
independently repeated on the new private arrays. Preserve the full local
workspace, logs, plans, fresh import manifests and sealed replay outputs for
authorized inspection. No original results or publication eligibility flags
have been modified. This is a full clean-environment replay with independently
reviewed aggregate results, not verified independent-operator/hardware
replication, quantum advantage, deployability, or universal security.

Original and replay each have zero cells passing the conjunctive operational
gate (1% test FPR, 80% TPR, 50% rare-class recall). BoT-IoT was the prospectively
locked evaluation: 740/900 cells satisfy FPR, 87/900 also satisfy TPR, none satisfy
the rare-class criterion, and no cell passes the joint gate. Development-source
gate evaluations are retrospective. The numerical-reproduction success does not
reverse the original empirical failure; the negative outcome is reproduced.

## Recheck the aggregate evidence

Obtain the three original ZIPs from the experiment operator (the repository does
not redistribute raw data or private per-pair scores). Verify their fingerprints
in `../v06_audit_20261220/integrity.json`. Use the supplied aggregate archive
and the published launcher/comparator at the recorded commit:

```powershell
python tools/review_reproduction_evidence.py --evidence PATH_TO_AGGREGATE.zip --original-dir PATH_TO_ORIGINAL_ARCHIVES --code-root . --out aggregate_review.json
```

The review script uses only the Python standard library. It is specialized to
this frozen full-matrix replay and rejects inconsistent data rather than
changing thresholds. A fresh execution under the original training commits
requires the separate procedure in `docs/INDEPENDENT_REPRODUCTION_PROTOCOL.md`.

# Q-FORT v0.1 independent archive audit (2026-12-16)

Status: operationally validated development artifact; NOT publication-qualified. No independent retraining was performed.

## Evidence
- Archive: QFORT_v01_UNSW_DEVELOPMENT_20261216_212838.zip
- SHA-256: cb5748c4c30a183ad05bef2300e73fd98acea8994d26a94c47c567c1ec843807
- Execution commit: 3b47273df8535c6d8a5a0107dfb1bed1f3dedc3c
- Results commit: 4f54ebef135c1498757a495ca7fbb2d426aa25a7
- ZIP CRC passed; 237/237 file SHA-256 digests matched with no missing or extra inventory entries.
- 198 unique runs, 198 trajectories of 15 rounds, 18 client manifests; CSV and JSONL agree within float precision.
- All 18 partitions: mutually disjoint train/reference/test indices, complete disjoint client allocation of training indices. This is not an independent raw-record leakage audit.
- For every seed, 2,292 train, 764 full reference, 765 test; incomplete reference removes 8 indices. All three original split hashes recomputed and matched.
- 2,390,275 original rows, 48,498 conflicting rows removed, 84,670 distinct nonconflicting feature vectors; sampled 3,821. Raw data not present in archive; source hash is a local fingerprint only.

## Representation diagnostic
Each row has 270 round observations. Divergence is the maximum absolute logit change on that round's reference set after shifting one client's first theta coordinate by 2pi; same weights reused, not a trust-score or full end-to-end invariance test.

| Model | Aggregator | Mean max absolute logit delta | Worst delta |
|---|---|---:|---:|
| periodic | fedavg | 0.1538933 | 0.3359082 |
| periodic | median | 0.00005408 | 0.00055704 |
| periodic | reference | 0.1540204 | 0.3339176 |
| periodic | circular | 8.369486e-8 | 2.384186e-7 |
| quantum | fedavg | 0.2760893 | 0.6582490 |
| quantum | median | 0.00006890 | 0.00122494 |
| quantum | reference | 0.2791486 | 0.6627923 |
| quantum | circular | 9.878918e-8 | 2.384186e-7 |

FedAvg and circular final macro F1 and MCC coincide in all 36 paired runs on canonical submissions. The diagnostic supports a restricted periodicity property, not superior predictive performance or robustness under malicious behavior.

## Scientific qualification failures
- Worms recall is zero in 198/198 runs, including fault-free approximate-IID. Floor effect precludes rare-class preservation inference. Reference has eight Worms samples before masking; test per-class support not in the archive.
- Severe feature-vector collapse (3.54% of original rows remain as distinct consistent vectors); deduplication changes class distributions. Preserve groups and multiplicity in later splits; report conflicts and per-class support before/after. Current sample covers 0.160% of original rows and is capped per class; not natural prevalence.
- Cells 2/3 have identical training/test/client allocations; 32/33 final F1 values identical, one differs by 6.2884e-5. This is not evidence of reference-coverage robustness.
- Cells 4/5 have identical training/test/client allocations but different fault clients for every seed: seed17 [2,7] vs [3,6], seed29 [4,7] vs [0,9], seed43 [0,7] vs [1,3]. In two seeds only the missing-reference condition also faults a designated rare-class holder. Do not attribute observed differences to reference coverage alone.
- Stale global state is a non-adaptive integrity fault, not a sufficient Byzantine attack suite.
- Mean matched quantum minus MLP macro F1: FedAvg +0.01262474 (12/18), median -0.02877061 (4/18), reference +0.01254659 (12/18); three seeds, descriptive only. No quantum advantage.
- Final reference losses lower on average than first-round losses, not a convergence guarantee. Need distinct validation split, stronger trainable baselines, class-sensitive training, learning curves and independent final holdout.
- Final Rz gates before CNOT and Z measurement are functionally redundant for this ideal topology; audit effective gradients and correct circuit before capacity-matched comparisons.
- Sum of reported model-run times 1765.572 seconds; CPU execution, not hardware speedup evidence.

## Git archive consistency
The curated bundle is present at published_results/unsw_development_v01_20261216_212129 (221 files). Independently reconstructed Git tree hashes for all 18 cell directories (216 audit and trajectory JSON files) and both metrics blob hashes match the repository after CRLF-to-LF normalization. Original byte hashes do not necessarily match Git blob bytes due to line-ending normalization: confirmed on metrics.csv and one trajectory against bundle_sha256.json. The original ZIP remains the byte-level canonical artifact. Preserve original history. Future result publication must use explicit byte-preserving Git attributes or canonical serialization and test the checksums from a clean checkout. Do not blindly renormalize the old bundle.

## v0.2 requirements
One consolidated development runner: four-way splits, source-group and support audits, central/local learnability controls, validation-only tuning and class-sensitive objectives, improved effective quantum parameters, matched scenarios, per-class support and confusion matrices, functional evidence and selective decisions, invariant aggregation and exact paired counterfactuals, clean/benign-fault controls, resumable run ledger, portable canonical inventories, and clean-environment verification. Freeze confirmatory hypotheses and independent split protocol only after development qualification. No performance target should be imposed to favor quantum models. Do not reuse v0.1 test partitions for confirmatory claims.

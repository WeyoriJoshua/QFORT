# Q-FORT v0.2 development archive audit — 2026-12-17

## Scope and provenance
- Archive: QFORT_v02_nf_unsw_v2_20261216_214912_871.zip
- Received archive SHA-256: `018eab479c8d76b2d0670c1d52e565e0e8d48c35c78f2ae635af242fdb710b85`. Not yet independently matched to the originating machine's archive hash.
- Source revision: `4010cb37501b2248064cfe9f6c320a25c0a50b26`.
- Dataset: NF-UNSW-NB15-v2, 2,390,275 observed rows, local CSV SHA-256 `05019e3ac8d55b3f074f9f042623bbbb1af2527b8b78558c69353ccb2ccefa3f`. Publisher checksum unavailable; this is a locally observed fingerprint, not independent publisher authentication.
- Publisher: [University of Queensland dataset overview](https://staff.itee.uq.edu.au/marius/NIDS_datasets/), [repository record](https://rdm.uq.edu.au/files/8c6e2a00-ef9c-11ed-827d-e762de186848) as recorded in the run manifest.
- CPU, Python 3.11.9, torch 2.5.1+cpu, NumPy 1.26.4; 10 clients; 25 rounds; one local epoch; seeds 17, 29, 43; eight matched scenarios.
- **Development only**. Manifest publication_eligible=false. No confirmatory quantum advantage, deployment efficacy, or guaranteed safety claim.

## Verification
- 685 archive files, 684 matching internal checksums excluding the checksum manifest itself, CRC pass.
- All 576 expected unique experiment keys, 14,400 ordered rounds, 21 central baseline JSON files, 12 local baseline JSON files, and 15 architecture screen JSON files present.
- Scalar CSV/JSON metrics agree; confusion-derived macro-F1, MCC, balanced accuracy, per-class and rare recall agree. Validation-selected round agrees with first maximum validation macro-F1. NLL and Brier matched as recorded, not recomputed from predictions.
- All selected group-sequence SHA-256 fingerprints agree; no selected feature-group ID overlaps train/validation/reference/test within a seed. The archive does not independently prove raw-data ingestion or unseen whole-population group assignments.
- Per-seed matched scenario aggregate client totals and non-target allocations agree; identical reference-group budget 1,558; stale/reverse fault client sets matched.
- Simulator parity (2,4,6,8 qubits, tested depths): maximum value error 5.55e-16, maximum gradient error 1.55e-15, periodic error <=4.45e-16. Numerical simulation, not physical hardware.
- Training-time sum of federated runs 7,920.24 seconds (excludes other work).
- Reproduce archive integrity checks with `python scripts/verify_v02_archive.py <explicit ZIP path>`. This verifier was run successfully on the uploaded archive.

## Aggregate performance
See [summary.csv](summary.csv) for all 24 model-method combinations. Each row averages eight scenarios × three seeds. Matched scenarios share data and are not independent replicates; no inferential claims are made.

| Model / aggregation | Macro-F1 | MCC | Rare recall |
|---|---:|---:|---:|
| Quantum / median | .4275 | .4627 | .2597 |
| Quantum / trimmed | .4240 | .4676 | .2536 |
| Quantum / reference | .4168 | .4376 | .3155 |
| Periodic / trimmed | .4061 | .4434 | .2484 |
| MLP / trimmed | .4051 | .4542 | .2131 |
| Quantum / FedAvg | .3875 | .4479 | .2002 |
| MLP / FedAvg | .3787 | .4335 | .1719 |
| Periodic / FedAvg | .3661 | .4258 | .1599 |
| Quantum no entanglement / FedAvg | .3267 | .4202 | .0225 |
| Quantum / EASA | .1695 | .1647 | .1446 |

Quantum FedAvg minus MLP FedAvg macro-F1 averages per seed: -.0850, +.0399, +.0714. Quantum versus classical periodic FedAvg: mean +.0214, wins 12/24. Central reference ceilings on the same development test samples: random forest macro-F1 .7841 and rare recall .9238; hist gradient boosting .7825 and .7976; quantum neural .6120 and .7243; MLP .6042 and .7686. Quantum FedAvg mean time 27.466 s vs MLP 3.620 s. Central models use pooled data, so these are reference ceilings, not equal-privacy FL competitors.

## Diagnosis of EASA failure
Primary EASA (excluding EASA-Euclidean) froze the server in 1,734 of 2,400 rounds (72.25%). It beat paired FedAvg macro-F1 in 2/96 configurations, both quantum-noent.

| Model | EASA minus FedAvg mean F1 | Fallback / 600 rounds | Honest reject fraction | Honest minority-holder reject fraction | Mean support suppression proxy |
|---|---:|---:|---:|---:|---:|
| MLP | -.1764 | 444 | .5656 | .6865 | .8936 |
| Periodic | -.1908 | 441 | .5936 | .6660 | .8905 |
| Quantum | -.2180 | 505 | .6540 | .7722 | .9355 |
| Quantum noent | -.1358 | 344 | .5176 | .6215 | .8328 |

Support suppression combines relative weights and global step attenuation, and is a proxy rather than a direct measure of learned knowledge. Honest and minority rejection rates are per-round means over the corresponding simulated role groups. Mean quantum EASA selected round 4.0833/25. In reverse-fault scenarios rejection of malicious updates coincides with widespread honest rejection; in stale-fault scenarios all compromised clients were deferred, not accepted.

Mechanism in the archived code: if class-macro upper evidence bound < -.005, reject; if full reference coverage and lower bound > .005, accept; otherwise defer at factor .35. With ten clients, weight cap .2 requires at least five nonzero contributors. If infeasible, global parameters are unchanged. Missing reference support makes full coverage impossible. Even non-fallback updates are attenuated by the factor-weighted step. The combination is incompatible with the observed honest heterogeneity. At first/last rounds, missing-reference EASA accepted no clients (378 deferred and 342 rejected over 720 client decisions); effective total weight averaged .1556 versus .3537 for full-reference conditions. This is a diagnosis of the implemented mechanism, not proof that evidence-based selection is inherently impossible.

## Geometry and identifiability
Equivalent +2π shift to one client's first angle, with recalculated evidence, on first/last rounds (48 per model/method across 24 runs):
- Quantum FedAvg mean max logit delta .1575; circular aggregation max 1.91e-6; EASA max 4.77e-7.
- Periodic FedAvg mean max logit delta .1162; circular aggregation max 9.54e-7; EASA max 1.19e-7.
- No changed EASA decisions observed in this test. Frozen rounds make invariance trivial in some EASA comparisons; circular aggregation results are the cleaner standalone signal.
- These are tested coordinate-shift invariance properties, not exhaustive gauge equivalence, proof of quantum-specific behavior, physical hardware results, or accuracy guarantees.
- The constructed identical-observation control demonstrates equal-prior error 0.5 in distinguishing two latent roles under an exact observation collision. It does not establish collision prevalence in realistic attacks or equality of harm.

## Data and validity limitations
- 48,498 conflicting-label rows excluded under the chosen 16-feature equivalence representation; 2,341,777 consistent rows, 84,670 distinct consistent groups. This changes population composition. Worms: 164 original rows, 107 excluded, 57 consistent rows, 39 distinct groups.
- Each seed's test set has only five distinct Worms groups and five Worms rows; high uncertainty. Worms recall positive in 63/576 runs (compared to v0.1's zero across all runs); quantum EASA detected none.
- Test/validation/reference are class-capped, not natural prevalence. Report operating-point and prevalence-sensitive security metrics separately in the next study.
- Central tuning, global train-only scaler and global class-weight estimates assume a trusted benchmark coordinator; these are not a privacy-preserving deployment protocol. Synthetic clients and faults are controlled interventions, not real organizations.
- The three seeds split the same corpus; they do not constitute independent datasets. Cross-seed uncertainty and external dataset replication are required.
- Because development test outcomes have been inspected, v0.3 development may use them to diagnose design limitations, but final confirmatory evaluation must use newly reserved data or an untouched external split and lock the method first.

## Proposed v0.3 gates (not yet implemented)
1. Separate toroidal representation canonicalization from evidence scoring so invariance can be tested independently of freezing. Preserve classical periodic control and non-entangled quantum ablation.
2. Replace binary client-wide exclusion with a bounded-influence liveness-safe aggregation strategy whose behavior under absent evidence is explicit. Use robust fallback rather than frozen global parameters when feasibility fails; distinguish evidence uncertainty from evidence of harm. Do not claim unconditional safety or malicious-intent identification.
3. Test class-specialist preservation using observable reference utility and controlled offline counterfactuals. Use hidden client role and class ownership only for evaluation, not as oracle inputs to the deployed aggregator. If reference support is absent, report ignorance and limits rather than inferring unobservable utility.
4. Ablate clipping, fallback, class-conditional evidence, and geometry independently. Compare against strong classical, periodic, robust, and reference baselines.
5. Add more independent dataset/client partition replications, natural-prevalence and stress-test views, budget-matched training, per-class uncertainty, false positives, honest update rejection, minority-support suppression, harmful update influence, liveness, and compute/communication costs. Use group-aware uncertainty and a predeclared confirmatory evaluation protocol.
6. Retain negative v0.2 results unchanged as development evidence.

This audit is an independently computed aggregate record, not a rerun of training. Full local curated bundle should be pushed via the existing RUN_V02.ps1 publication workflow; do not publish raw dataset, group membership NPZ, virtual environments, or unreviewed artifacts.

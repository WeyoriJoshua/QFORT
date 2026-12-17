# Q-FORT v0.3 NF-UNSW development audit — 2026-12-17

## Provenance and verification

- Source archive: `QFORT_v03_nf_unsw_v2_20261217_014339_437.zip`.
- Received SHA-256: `139b71c759be1c3794c6ec7e1a39ed2c0ec6b3bf0889e072efce133424179306`.
- Training revision: `f1169415368a122652fd66122f70d05252415d95`. Python 3.11.9, torch 2.5.1+cpu, NumPy 1.26.4. Exact simulated circuits, not a hardware experiment.
- Baseline ZIP SHA-256: `018eab479c8d76b2d0670c1d52e565e0e8d48c35c78f2ae635af242fdb710b85`. Curated baseline inventory SHA-256: `f83c6d983a850bc0b1dce33249d863d165459306f7c7edac6f7ced2a0cec9218`, verified against the GitHub v0.2 bundle.
- Source CSV fingerprint: `05019e3ac8d55b3f074f9f042623bbbb1af2527b8b78558c69353ccb2ccefa3f`, 2,390,275 observed rows, unchanged from v0.2. Publisher checksum unavailable; local fingerprint only. Archive hashes are computed on received ZIPs, not matched to a separate originating-machine hash.
- Official source record: https://rdm.uq.edu.au/files/8c6e2a00-ef9c-11ed-827d-e762de186848.
- PASS: ZIP CRC, 616 files and 615 internally verified checksums; 552 new runs, 576 reused controls, 1,128 records; 13,800 new ordered training rounds.
- Exact archived selected group sequences (three seeds), split audit/scaler, and all 24 client/reference partition arrays match v0.2. Selected splits have no group-ID overlap.
- Every inherited result matches the corresponding original v0.2 JSON, not merely an aggregate. Every new record agrees with CSV, selected validation maximum, and stored capped and population confusion-derived metrics. NLL/Brier are checked for CSV agreement as recorded, not recalculated from individual probabilities. Summary, paired deltas, seed summaries and diagnostic summaries were independently recomputed.
- All 13,800 new rounds obey the logged weight floor/cap; 11,400 clipped rounds obey the recorded direct-contribution and step norm bounds (2,400 explicit no-clip ablation rounds excluded). The verifier checks stored records and arithmetic, not unlogged parameter vectors or independent retraining. No numerical inference of malicious intent or unconditional Byzantine robustness.
- Both GitHub push workflows on training revision completed successfully. The uploaded development campaign completed. No new experiments need to be repeated to archive v0.3.

Reproduce this audit:
```powershell
python scripts/verify_v03_archive.py artifacts/QFORT_v03_nf_unsw_v2_20261217_014339_437.zip artifacts/QFORT_v02_nf_unsw_v2_20261216_214912_871.zip
```

**Manifest publication_eligible=false.** These are development results on a corpus already inspected in v0.1/v0.2. Three seeds share the dataset and have dependent matched scenarios; do not treat the 24 rows as independent samples.

## Primary results (class-capped test, 24 matched cells per model-method)

| Architecture | FedAvg F1 | EASA F1 | Q-FORT F1 | Q-FORT MCC | FedAvg rare recall | Q-FORT rare recall |
|---|---:|---:|---:|---:|---:|---:|
| MLP | .378724 | .202368 | .405721 | .453000 | .171876 | .148454 |
| Periodic | .366075 | .175240 | .412778 | .462135 | .159924 | .212320 |
| Quantum | .387473 | .169483 | .457509 | .471127 | .200249 | .334246 |
| Quantum without entanglement | .326728 | .190887 | .364180 | .431912 | .022536 | .076853 |

Q-FORT beat EASA macro-F1 in 96/96 matched cells. Q-FORT beat FedAvg in 77/96 macro-F1 cells (MLP 16, periodic 20, quantum 20, noent 21). Quantum Q-FORT improved over quantum FedAvg by .070037 macro-F1 (~18.1% relative), .023265 MCC and .133997 rare recall (~66.9% relative); 20/24 and 22/24 wins for F1 and rare recall. Seed-level quantum F1 deltas vs FedAvg: +.06172, +.10334, +.04505. Quantum Q-FORT beat the strongest prior mean F1 quantum median (.427465) by .030044, 18/24 matched wins. The best v0.3 mean F1 ties the Euclidean and no-fallback variants on ordinary training. Central v0.2 random forest (.7841 F1) is substantially stronger than any federated neural model, but has pooled data access and is not an equal-privacy competitor.

Quantum Q-FORT vs full Q-FORT MLP: mean F1 +.05179 (18/24 wins; seed deltas -.03394,+.08736,+.10194). Versus periodic: +.04473 (9/24 wins; seed deltas -.03694,+.18594,-.01481), so average benefit is seed-sensitive. Versus noent: +.09333 (22/24 wins; seed deltas +.06697,+.16821,+.04480); rare recall +.25739. The simulator uses classical hardware and full quantum Q-FORT mean runtime ~28.04 s vs MLP ~3.81 s. No quantum advantage or speedup claim is warranted.

## Liveness and direct influence

Primary EASA v0.2 had 1,734/2,400 frozen global updates. Primary Q-FORT v0.3 has **zero recorded zero steps in 2,400 rounds**, and zero across all 13,800 new rounds. Its effective client count averaged 8.17–8.57 out of ten across architectures. The maximum observed weight for the weighted variants was .175, and the maximum clipped direct contribution norm was .35 (bound .4 with radius <=2); no-clip variants sometimes exceed .4. The log-based term bound does not establish robustness to arbitrary replacement, since weights/radius can change with a replacement.

Full Q-FORT never invoked its uniform fallback. All 647 fallback rounds occurred in the no-specialist ablation (MLP 173, periodic 192, quantum 213, noent 69). Thus the full variant and no-fallback ablation have identical non-time recorded performance; fallback itself has not demonstrated a contribution to ordinary campaign outcomes. Its feasibility property still holds by construction, and fallback design can be tested in a specifically qualified missing-all-evidence stress condition. Do not claim that fallback caused the observed improvements.

Quantum Q-FORT mean support suppression proxy .2558 vs v0.2 EASA .9355; note v0.3 proxy includes actual clip scales while v0.2 includes absolute step attenuation. It is a proxy for influence weighted by target class allocation, not preserved private knowledge or causal benefit. No clinical or real-world deployment interpretation.

## Ablation findings (quantum)

| Variant | F1 | MCC | Rare recall |
|---|---:|---:|---:|
| Full | .457509 | .471127 | .334246 |
| No specialist | .439952 | .468024 | .260593 |
| Uniform | .419619 | .465961 | .233465 |
| No clip | .452256 | .465900 | .318904 |
| Euclidean | .457509 | .471127 | .334246 |
| No fallback | .457509 | .471127 | .334246 |

Specialist term: +.01756 F1 and +.07365 rare recall over no-specialist (16/24 F1, 18/24 rare recall wins). Full vs uniform: +.03789 F1 and +.10078 rare recall. Clipping gains for quantum are modest; full clipping decreases mean F1 against no-clip in MLP and periodic models. For the MLP full Q-FORT has **lower** rare-class recall than FedAvg by .02342 and trimmed mean by .06469. Therefore specialist evidence does not universally protect minority classes. The specialist term selects best observed-class evidence, not explicitly rare-only information.

Largest quantum macro-F1 deltas vs FedAvg occur under simulated reverse_full +.17255 and reverse_missing +.14412. IID clean +.00043, non-IID clean +.00317, concentrated_clean +.04944, concentrated_missing +.03176, stale_full +.07706, stale_missing +.08178. These are only two controlled fault interventions; no general adaptive attack resilience claim.

## Representation invariance: strong signal plus numerical defect

At first/last rounds, with a +2pi change to first client's first angle and evidence recomputed (48 tests per periodic architecture/method):

| Architecture | Full max logit delta | Euclidean max logit delta |
|---|---:|---:|
| Entangled quantum | 1.90735e-6 | 2.287647 |
| Classical periodic | 1.90735e-6 | 2.002622 |
| Quantum noent | .00259113 | 1.742434 |

Excellent near-invariance on full quantum/periodic checks, not unique to quantum. Unperturbed training predictions are indistinguishable for Euclidean/full variants, so no evidence that geometry improves ordinary predictive performance; controlled representation shift experiments isolate the benefit. **Four noent representation checks exceed 1e-5**, all seed 17 stale_full/stale_missing at rounds 1 and 25. In each, client zero's original update norm is exactly zero and the adaptive radius is below its ceiling. Likely mechanism: a floating-point +2pi residual makes a previously zero update enter the strictly-positive-norm median used in the adaptive radius selection. Inserting a hypothetical residual 1e-7 into the archived first-round norm vector changes the computed radius from .88981013 to .87730472 (largest observed logit delta .00259113). This mechanism is strongly indicated, not reconstructed from unavailable parameter states. Fix in a separate version with a predeclared numerically stable radius statistic (or explicit near-zero treatment), test zero/stale and angle seam cases, and qualify matched representation-shift stress conditions before claim precise invariance. Preserve the original v0.3 results; do not silently replace them.

## Rare classes and operational validity

Training/reference split caps support learning but alter prevalence. On capped test, rare metric macro-averages Worms, Backdoor and Reconnaissance. Quantum full vs FedAvg class recalls:
- Worms .08333 vs .10833 (decreases; only three vs four of 24 cells with nonzero recall).
- Backdoor .36582 vs .09842; Reconnaissance .55358 vs .39400.
The rare-class improvement is mainly Backdoor and Reconnaissance, **not Worms**. Each seed has only five distinct held-out Worms feature groups. No strong claim about this class, and no proof that absent-class evidence can be inferred.

New population evaluation weights every consistent holdout group by original multiplicity. Population includes 341,834/320,074/285,751 rows in seed 17/29/43 respectively (~97–98% benign). Conflicting-label groups excluded (48,498 original rows, including 107 Worms); this is not an untouched naturally sampled network, and reuse of inspected corpus still makes it development.

| Full Q-FORT model | Population F1 | MCC | Binary FPR | Binary TPR |
|---|---:|---:|---:|---:|
| MLP | .261107 | .330223 | .143862 | .992581 |
| Periodic | .238469 | .290490 | .162473 | .987515 |
| Quantum | .265566 | .331675 | .146468 | .993503 |
| Noent | .199395 | .224796 | .217248 | .985626 |

Quantum full mean FPR 14.65%, range .005814–.445108; unacceptable as a typical production alert budget unless a particular deployment justifies it. The binary TPR is 99.35%, but cannot compensate for the false alarm burden; population multiclass F1 .2656. Population metrics are only available for new v0.3 variants and cannot directly be compared to v0.2's capped test. Report operating-point tradeoffs (validation-only threshold selection, untouched test FPR/TPR and precision), classwise support, calibration and compute costs. Avoid post-hoc threshold selection on test.

## Next consolidated research phase (proposed, not implemented)

1. Lock v0.3 results, correct numeric zero/angle stress issues in a separately recorded revision; targeted invariant and missing evidence tests, no blanket rerun of development.
2. Add controlled representation shift and broader bounded fault stress, plus explicit missing-reference-all condition. Separate direct norm bound from replacement influence; quantify actual degradation and avoid claiming unconditional attack resistance.
3. Use official independent NF-ToN-IoT-v2 and NF-CSE-CIC-IDS2018-v2 after verifying import and group feasibility. Freeze a new evaluation protocol before inspecting confirmatory test outcomes. Include natural-prevalence group-aware test, false-alarm target selected only on validation, more independent replication units, and meaningful stronger classical and reference/robust FL controls with comparable tuning/compute budgets.
4. Retain EASA failure and v0.3 ablation nulls as research findings, not hide them. Establish statistical estimates with appropriate dataset/seed/partition units rather than pseudoreplicating related scenarios. No quantum speedup, general gauge invariance, privacy, or deployment claims.
5. Preserve curated results only (no raw dataset or membership NPZ) in GitHub; full local archive kept for independent audit. The audit and summaries under this directory are not the full curated result bundle.

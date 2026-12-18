# Q-FORT v0.5: ambiguity-inclusive, reference-adaptive development

Protocol frozen in code before v0.5 training, following the retrospective
v0.4 audit of 18 December 2026. **Development, not independent confirmation.**
Prior versions, data and results are immutable. No outcome is assumed.
The new research hypothesis is that bounded geometry-aware aggregation with
a sample anchor can reduce excessive suppression when reference evidence is
incomplete, while preserving detection at independently calibrated alert
operating points. The proposed mechanism does not establish a quantum
advantage, a formal Byzantine guarantee or novelty relative to all literature.
The final confirmatory protocol requires genuinely independent evidence.

## 1. Data and conflict-inclusive analysis

Reuse verified raw CSV imports from the existing registry:

| Registry key | Expected rows | Official source |
|---|---:|---|
| nf_ton_v2 | 16,940,496 | [NF-ToN-IoT-v2 official record](https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5) |
| nf_cic_v2 | 18,893,708 | [NF-CSE-CIC-IDS2018-v2 official record](https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848) |

See [UQ dataset overview](https://staff.itee.uq.edu.au/marius/NIDS_datasets/).
Retain citations and source conditions. Locally imported SHA-256 checks bytes
against the recorded import and does not authenticate the publisher when
no independently supplied checksum is available. No raw CSV or cache is
published. If the verified v0.4 audit cache is locally available, reconcile
all source class counts, excluded mass and consistent groups exactly.
v0.4 audit observed 7,468,134 ambiguous rows (ToN) and 8,251,099 (CIC);
v0.5 must retain them, not assume they are mislabeled.

Keep the same 16 numeric feature fields as v0.4 to isolate the change in
handling ambiguity; no identifiers, addresses, timestamps, ports or target
fields. A group is the exact parsed float64 selected-feature tuple (signed
zero canonicalized). Its label histogram H[g,c] contains all original rows,
including mixed labels. Build a checksum-sealed disk-backed cache with
SQLite, no approximate hash key. Compute the observed deterministic
classification accuracy ceiling:

    A* = sum_g max_c H[g,c] / sum_g sum_c H[g,c]

The binary ceiling uses benign versus the sum of attack labels. These are
empirical upper bounds for deterministic predictions using only the selected
feature representation on this finite corpus, **not** estimates of general
Bayes error, label corruption or deployment performance. Report both at
source and partition level. The audit must account for every row.

## 2. Leakage-aware, mass-aware partition and sampling

Use a newly defined fixed group-level outer split (seed 202702) with target
group proportions 55/10/10/10/15% train/validation/reference/calibration/test.
Stratify by dominant group class, reserve at least one group per role where
possible, then assign up to the 2,048 highest-mass groups per dominant class
greedily to minimize incremental normalized class-mass deviation subject to
group-count quotas. Randomly allocate remaining groups within residual quotas.
This is a deterministic heuristic; giant groups can still make exact mass
balancing impossible. Report actual group and row counts by class and role.
All groups belong to exactly one role. Require every class in every role and
all five seed plans qualified before training; fail rather than silently drop
classes or alter budgets. Exact feature-group isolation is not independent
network site, session or time isolation. Because v0.4 results were inspected
on the same source corpora, this is NOT a genuinely independent confirmation.

Each training/validation/capped test stratum samples up to 1,200/300/300
rows per class respectively: first sample distinct group/class pairs, then
sample extra multiplicity without replacement within selected pairs until
cap or available rows. A mixed group may supply different class labels;
all its training pairs stay within one client. Retain actual group IDs,
labels, partitions and counts in local-only NPZ files. Server reference
cap is 300 distinct group/class pairs per class (one observation per
group per class, possibly shared feature vector across different classes).
The same input can have conflicting labels, not independent observations
across those classes. Reference uncertainty scores remain descriptive.

Target concentration: choose the least prevalent eligible training attack
class (at least ten distinct selected groups and three reference pairs in
the external profile); the metric uses up to three least prevalent training
attack classes. Dirichlet alpha .5 group allocation by sampled dominant
class, except all groups containing sampled target labels are assigned to
all clients or to two designated holders. Non-target groups remain fixed;
other labels in mixed target groups necessarily co-move, audited explicitly.
Matched full/missing reference sets use equal numbers of group/class pairs;
the target-label observations are omitted in the missing set, while some
identical inputs with other labels may remain. This is missing class-label
evidence, not necessarily complete removal of its feature patterns.
Empty client or unmatched reference budget fails qualification.

## 3. Reference-adaptive geometry correction

For each participating client i with reported positive sample size n_i,
receive the tangent update d_i (wrapped periodic angle coordinates into
[-pi, pi)). Let

    R = clip(2 median_i ||d_i||, 0.05, 2)
    v_i = d_i min(1, R / max(||d_i||, 1e-30))
    C = min(1, 2 / N)
    p = capped_proportional(n, C)
    q = v0.4 Q-FORT evidence weight (same descriptive class bounds)
    Q = (1/K) sum_c 1[n_ref,c >= 3] n_ref,c / (n_ref,c + 10)
    lambda = 0.5 Q^2, or zero when v0.4 detects all unknown/adverse evidence
    w = (1-lambda) p + lambda q
    delta = sum_i w_i v_i

The class reference counts are identical for all clients. The implementation
averages the corresponding reliability for each client (equivalent for
this shared reference). No private class labels or fault roles are used
to choose weights. Sample size is observable and assumed truthful for this
simulation; no claim about malicious sample-count inflation or privacy.
The anchor and evidence weights are feasible probabilities capped at C;
therefore sum w_i=1, w_i <= C, w_i >= (1-lambda)p_i >= 0.5 p_i,
||w_i v_i|| <= C R and ||delta|| <= R. This is a bound on each direct
contribution and the aggregate, not on Byzantine replacement sensitivity,
nor a guarantee of preserving actual rare-class accuracy. When evidence
is unknown/adverse, return the capped sample anchor, not uniform weights.
No use of held-out validation/test labels in aggregation. Large-client
anchors still have a cap, and clipping may suppress genuine specialists.
Compare the original v0.4 method on the same new data/selection protocol;
do not compare v0.4 and v0.5 raw scores as if their data were matched.

## 4. Fixed matrix and model selection

Both corpora, seeds 101/103/107/109/113, ten simulated clients, 25 rounds,
one local epoch. Four models: MLP, periodic classical, entangled quantum,
nonentangled quantum. Same four-qubit depth-two models as v0.4 and CPU
simulator/backend. Five methods: FedAvg, coordinate median, reference-only
weights, original Q-FORT, adaptive Q-FORT. Five scenarios:

- non_iid_clean
- concentrated_clean (two holders, full reference)
- concentrated_missing (same partition, equal-budget missing target reference)
- reverse_missing (20% synthetic reversed updates)
- noise_40_missing (40% bounded synthetic random update faults)

All methods in a matched cell share start, partitions, reference, role
selection, local optimizer, hyperparameters, and class weighting rule.
No adaptive real-world attackers, network deployment or hardware speedup.
Geometry equivalence diagnostics are run in the first and last rounds of
all angle-bearing models. Empty/adverse fallback is unit-tested.
Total: **500 runs and 12,500 rounds per corpus; 1,000 runs and 25,000 rounds
overall**. Synthetic gate: 100 runs × two rounds, four clients and one seed.

New validation-only tuning and checkpoint utility is the equal-weight
average of capped validation multiclass macro F1 and the standardized
binary partial ROC AUC over FPR 0–5%. Fixed 2×2 tuning grid
(lr .003/.01, standard/sqrt_inverse), 20 central epochs, first highest utility
wins; federated checkpoints selected by the same rule and first tie.
Capped validation class mix differs from natural prevalence: selection
utility is a development surrogate, not the operational test estimate.
No calibration/test-based checkpoint or hyperparameter selection.
A pooled training-only standardizer is a simulation assumption.

## 5. Operating points and sample uncertainty

Population calibration and test: cap 2,048 distinct group/class pairs per
class. If more, take top 20% of cap by multiplicity with certainty and sample
the remainder uniformly without replacement. For pair count m and
inclusion probability pi, initial Horvitz-Thompson weight m/pi;
poststratify within each class to the known exact role-class flow count.
This produces known role prevalence but estimated within-class prediction
totals; non-census ratios are not guaranteed unbiased. Do not claim original
network deployment prevalence. Group-balanced secondary weights each pair
by 1/(number of labels present in that group × pi), an estimate of equal
group mass divided across its observed label possibilities. Evaluate ambiguous
and pure groups separately; unsupported classes in these subgroups are
explicitly listed, excluded from subgroup recall/macro averages, and absent
binary rates are null. Their subgroup flow mass is estimated, not a census.

For class logits z use logsumexp(attack logits)-benign logit as attack
score. Freeze 1% and 5% empirical FPR thresholds using calibration benign
score and design weights only, strict > with tied scores conservative.
Test unchanged; a threshold fitted at 1% is not a guaranteed test FPR.
Reported conditional design standard errors use linearized ratio variance
for simple random sampling without replacement within each noncertainty
class stratum; combine class TPR components by class mass. They exclude
training, uncertain threshold, future distribution and model variability,
and are not confidence guarantees. A zero census sampling SE does not imply
zero scientific uncertainty. Threshold selection is unchanged by SE; no test
threshold optimization. Report binary TPR, realized FPR, precision, rare-class
multiclass recall, macro F1, pAUC, full ROC/AP and confusion matrices; tradeoffs
and all target exceedances are mandatory.

Save local calibration and test attack scores, raw argmax, best attack label
and capped-test argmax; exact prediction reconstruction via separate audit
before staging. This fixes a v0.4 audit gap without publishing per-group
predictions, raw features or labels. The independent score audit checks
recorded scores and predictions, not original logits or retraining.

## 6. Analysis and research decision

Report paired adaptive contrasts with **every** concurrent control separately,
per scenario/architecture/corpus, and per-seed averages. Main endpoints:
flow-weighted macro F1, rare-class recall, and detection TPR together with
realized FPR at the 1% empirical calibration target. Secondary: 5% target,
partial AUC, group-balanced macro F1, capped macro F1/MCC, ambiguity-stratum
accuracy, support suppression, clipping, fallback, geometry discrepancy,
communication and CPU runtime. A 1% target exceedance is a failed operating
point, regardless of TPR gain. A lower suppression proxy is not proof of
specialist accuracy. Directional benefit should be replicated across both
corpora and credible controls, not selected favorable cases. Five seeds
share one held-out split and scenarios share data; effects are descriptive.
No automatic publication eligibility, hypothesis tests pooling rounds, or
quantum superiority claims. After audit, freeze a genuinely independent
confirmation protocol and literature-based novelty assessment.

## 7. Windows execution

From the existing project directory with clean tracked files, simply:

```powershell
git pull --ff-only origin main
.\RUN_V05.ps1
```

Existing verified imports are reused. If missing, supply `-TonCsv` and
`-CicCsv` paths to the extracted official files. The launcher verifies
dependencies and all tests, runs and audits the 100-cell synthetic campaign,
qualifies both datasets, executes and audits both full campaigns, compresses
and verifies archive hashes, and prepares curated results. It does not
automatically push unreviewed results. The local ambiguity-inclusive cache
and score NPZ archives take additional disk space. Keep enough free space for
the raw copies, SQLite temporary database, cache and archives. CPU runs may
take hours, and actual qualification remains mandatory.

Resume at completed experiment boundaries under the same committed code
and environment; for example:

```powershell
.\RUN_V05.ps1 -Datasets nf_ton_v2 -ResumePath "results/v05_nf_ton_v2_TIMESTAMP"
```

Before publishing, review and commit only `published_results/v05_*`.
Do not commit raw data, score NPZs, membership NPZs, archives or environments.
Full local ZIP files are for controlled audit. The score audit verifies
all hashes and matrix coverage and re-evaluates recorded predictions; a
publication-grade independent training reproduction is still outstanding.

# Q-FORT v0.3: bounded, uncertainty-aware tangent aggregation

**Development protocol; not a frozen confirmatory analysis or performance claim.**
The v0.2 archive is retained unmodified. It demonstrated 72.25% structural fallback
(frozen updates) in primary EASA, and poor macro-F1 relative to FedAvg. v0.3
tests whether a deliberately different rule improves learning without relying
on hidden client roles or absent-class labels.

## Design and scope

For each client i, let d_i = state_i - base. For periodic angle coordinates,
canonicalize each difference to [-pi, pi); use ordinary differences elsewhere.
Clip each entire vector to radius R = min(2, max(.05, 2 median positive norm)).
A fixed ceiling bounds direct contributions even though the radius is adaptive.
This is weighted **tangent** aggregation rather than a circular Fréchet mean.
The seam at antipodal differences is a mathematical limitation; the
implementation uses a deterministic tie convention. The claimed representation
invariance is only independent integer-2pi coordinate shifts in the modeled
periodic architecture (subject to finite precision); not general quantum
gauge equivalence.

Compute per-distinct-reference-group clipped cross-entropy improvement in
[-2, 2] on the candidate local state versus base. At least 3 reference groups
are required for a class estimate. A class with fewer observations remains
unknown. Shrink each class mean by n/(n+10); use descriptive +/-1.96 sample
standard-error scores. These are neither distribution-free risk bounds nor
calibrated, simultaneous or sequential confidence intervals.

For client i, the observed-class macro shrinkage mean m_i, average upper
score h_i, best nonnegative lower class score s_i and observed-class coverage
c_i define score c_i (m_i - max(0,-h_i) + s_i). The specialist term is a
hypothesis: a useful class-specific signal should not be erased by a negative
macro average. It does not guarantee preservation of a class missing from
reference. The unit of evidence is a feature group rather than duplicate rows.
Scores are logit-scaled by 3 and clipped to [-6,6]. Cap normalized probabilities
at 2/n by proportional water filling, then mix with 25% uniform weight.
Each weight is at least .25/n and at most min(1,2/n), so the optimization is
always feasible. If all evidence is unavailable, or all available upper scores
are negative without any positive specialist lower score, use uniform weights
with the same clipping. There are no binary rejections or feasibility-triggered
frozen updates. Genuine zero or cancelling steps are possible; log them.

Let u_i be the clipped tangent. The step is sum_i w_i u_i. Then
||w_i u_i|| <= min(1,2/n) R <= 2 min(1,2/n) and ||step|| <= R.
This is a deterministic *direct term norm* bound conditional on the realized
weights and clipping radius. Replacing a client can change all weights and R;
the bound is not a Byzantine convergence guarantee or a replacement-influence
theorem. No privacy, malicious-intent prediction or guaranteed attack detection
claim. The simulator uses trusted global training-only scaler/class weights.

## Predeclared experimental matrix

- Models: parameter-comparable classical MLP, classical periodic, entangled
  exact quantum simulator and matching non-entangled circuit.
- Same eight matched development scenarios as v0.2: IID, non-IID, concentrated,
  missing target-class reference, two simulated faulty-client interventions
  (stale and update reversal), each with full/missing reference as appropriate.
- Seeds 17,29,43; 10 clients; 25 rounds; one local epoch; central tuning uses
  validation macro-F1. Same split/caps/initialization as v0.2.
- 23 new model-method combinations per scenario: full Q-FORT, no-specialist,
  uniform (no trust scoring), no clipping, no fallback; additional Euclidean
  ablation on the three periodic architectures. The no-clip negative control
  explicitly does not satisfy the direct-term bound.
- **552 new training runs (13,800 rounds)**. On NF-UNSW-NB15-v2, reuse all 576
  archived v0.2 controls and training hyperparameters only after checking sealed
  baseline, source SHA-256, configuration, split/scaler audits, scenario designs,
  and experimental identities. Total 1,128 compared records. No v0.2 reruns.
- On additional imported datasets, there are 552 new and 576 fresh legacy
  controls per eligible dataset, plus validation-only tuning. Dataset-specific
  class-support/split feasibility is mandatory; do not silently drop a class or
  reduce the number of clients. Large corpora require sufficient RAM.
- Same class-capped evaluation for all method comparisons. For new v0.3 models
  also evaluate full consistent held-out feature-group population, weighting
  each group by original row multiplicity. Report multi-class F1/MCC/recall,
  binary FPR/TPR, NLL and Brier. Excluded contradictory groups are not represented;
  these prevalence-sensitive metrics are not comparable to v0.2's capped metrics.
- No inference over 24 dependent scenario rows as if independent samples. Compute
  within-seed/scenario paired deltas, then seed-level summaries. Preserve per-class
  support and confusion. Three seeds on one corpus do not establish significance,
  confirmed superiority, or novelty. Use new untouched holdout/external data in
  the later frozen confirmatory protocol.

## Reproducible execution

Existing v0.2 curated results must remain in the repository. Official UQ dataset
records are in `data/sources.json` (`python -m qfort.data sources`); download the
CSV from the publisher and import with `python -m qfort.data import --dataset ID
--file PATH`. Use an independently supplied SHA-256 when available; a local
fingerprint is not publisher authentication. Do not automatically fetch from
unverified mirrors. All three publisher records are landing pages, not direct
binary URLs.

```powershell
git pull --ff-only origin main
.\RUN_V03.ps1 -Datasets nf_unsw_v2
```

Optional once the additional datasets have actually been imported and verified:
```powershell
.\RUN_V03.ps1 -Datasets @("nf_ton_v2","nf_cic_v2")
```

Run one integrated campaign, with automated tests and synthetic smoke as gates.
CPU exact simulation; no GPU speed claim. Resume an interrupted dataset using
`-Datasets ID -ResumePath "results/v03_ID_TIMESTAMP"` with the same source,
code revision, environment and manifest; completed experiment files are reused.
Do not modify code mid-campaign. Full ZIP + SHA256 and checksum-sealed curated
folder are produced. Review before committing only the curated folder. Raw CSV,
private membership NPZ, virtual environments and local ZIP are not pushed.
Full archive includes selected group/partition indices for local audit only.

Baseline provenance: v0.2 source revision 4010cb37501b2248064cfe9f6c320a25c0a50b26,
curated bundle `published_results/v02_nf_unsw_v2_20261216_214912_871`.
Development v0.3 does not replace or reclassify v0.2's negative EASA finding.

# Q-FORT v0.4 — independently qualified external replication

Predeclared engineering and scientific protocol, 17 December 2026. The
v0.3 UNSW development results remain unchanged. v0.4 is an external
replication candidate, **not** a claim of confirmatory effectiveness or
quantum advantage. No real-data outcome is available until execution and audit.

## Questions and planned comparisons

1. Does the bounded, geometry-aware, class-conditional server aggregation
   improve macro F1, MCC and rare-class recall relative to FedAvg and stronger
   controls in two additional corpora?
2. At independently calibrated 1% and 5% empirical benign false-alarm targets,
   what alert recall, rare-class recall, precision and actual held-out FPR
   are obtained? Report failures as well as successes.
3. Under reference class omission, stale/reversed/random synthetic client
   updates, and equivalent angle reparameterization, how do direct contribution,
   specialist support suppression, coverage, fallback, and model utility change?
4. Does the quantum branch differ from the periodic classical, nonentangling
   quantum, and ordinary MLP branches under the matched aggregation protocol?

No pooled ranking across source protocols: v0.3 used a different partition and
operating-point policy. External replication means **training and testing
separately within each corpus**, not training on one and transferring to another.

## Source provenance and data qualification

| Dataset | Registry key | Official expected CSV rows | Official source |
|---|---|---:|---|
| NF-ToN-IoT-v2 | nf_ton_v2 | 16,940,496 | [UQ record](https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5) |
| NF-CSE-CIC-IDS2018-v2 | nf_cic_v2 | 18,893,708 | [UQ record](https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848) |

See the [UQ dataset overview and recommended citations](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
and repository `data/sources.json`. Follow provider conditions and cite
the original datasets and NetFlow conversion work; never redistribute raw data.
Download from the official records, extract the named CSV files, verify the
expected row counts and schema, and fingerprint the locally imported bytes.
A local SHA-256 alone is not a publisher-authenticated checksum. If the publisher
provides an independently verified hash, import with `--sha256 HASH`.

Use the existing 16 numeric flow fields, excluding raw addresses, ports and
timestamps. Group identical parsed float64 feature vectors with an exact
disk-backed SQLite key across CSV chunks. All contradictory-label feature groups
are excluded and counted by class; nonfinite inputs and inconsistent labels
are errors. The checksum-verified cache is local only. Exact feature grouping
does not establish host, session or temporal independence, nor independence
from duplicated underlying traffic across dataset families.

Fixed class-stratified outer split of feature groups, seed 202701:
approximately 55% train, 10% validation, 10% reference, 10% calibration,
15% test; small classes get at least one group in each split. Fail explicitly
on insufficient support, missing classes or unqualified client/reference
designs; do not silently remove classes or change the budget. The rare class
metric averages recall for up to three least prevalent attack classes in the
outer training split. The concentrated class is the least prevalent eligible
attack with enough selected distinct train and reference groups; may differ
from the rare-metric set. Train-only pooled standardization is a simulation
assumption, not a privacy guarantee.

Sample caps, per class: train 1200 rows, validation 300 rows, capped test 300
rows; reference 300 distinct groups. Repeated rows remain in one client.
Population-weighted calibration and test use at most 2048 groups per class:
all groups when below cap, otherwise the largest 20% of the cap selected with
certainty and the remaining groups sampled uniformly without replacement.
Each selected group receives multiplicity divided by its inclusion probability
(Horvitz–Thompson weighting). Population metrics are ratios of estimated totals,
not an exact census, where groups were subsampled. Conflicting-label rows
are excluded from this estimand. Calibration/test sample IDs are held fixed
across all seeds and controls, and disjoint from train/validation/reference.

## Matrix (per source)

Five seeds: 101, 103, 107, 109, 113. Ten simulated clients, 25 federated rounds,
one local epoch, CPU, fixed batch size 128, four-qubit depth-two circuits. All
methods for a given model, seed and scenario share starting weights,
partitions, reference sets, fault roles, and the central validation-tuned
learning rate and training objective selected from the fixed 2×2 grid
(20 central epochs). Federated class weights are derived from each local
training set. Best checkpoint selected only by validation macro F1. No test
selection, tuning or early stopping. Test all predeclared cells; no cherry-picking.

| Scenario | Runs per seed |
|---|---:|
| IID clean | 22 |
| Dirichlet alpha 0.5 clean | 22 |
| Two-holder concentrated clean, full reference | 22 |
| Two-holder concentrated clean, missing target reference | 22 |
| Concentrated 20% stale, full reference | 22 |
| Concentrated 20% stale, missing reference | 22 |
| Concentrated 20% reversed, full reference | 22 |
| Concentrated 20% reversed, missing reference | 22 |
| Empty reference | 8 |
| Equivalent 2π parameter representation shift | 9 |
| 40% bounded random update fault, missing reference | 11 |
| **Total** | **204** |

Core 22 cells: MLP and classical periodic each with FedAvg, coordinate median,
20% coordinate trimmed mean, reference-only weighting, reference-normalized
cosine-trust comparator and Q-FORT. Quantum uses those six and Q-FORT uniform
and no-specialist ablations. Quantum without entanglement uses FedAvg and
Q-FORT. Empty reference compares FedAvg and Q-FORT for all four models.
Equivalent representation compares FedAvg, Q-FORT and Euclidean Q-FORT for
three angle-bearing models. The random fault tests FedAvg, median and Q-FORT
for three main branches and two controls on the nonentangling branch.
IID is simulated class allocation, not independent physical network sites.
Full/missing reference sets are equal in distinct-group budget; target class
omission is paired and non-target training allocation held fixed. Faults are
synthetic parameter perturbations, not real operational attacks or a claim
of worst-case adversarial resilience.

**1,020 runs / 25,500 rounds per source; 2,040 runs / 51,000 rounds overall.**
Synthetic preflight: 72 runs, two rounds, one seed and four clients. It is
a gate, not a reported research result.

## Numerical revision and controls

Periodic client deltas are wrapped to [-π, π); the clipping radius is
clip(2 median(all client tangent norms), 0.05, 2). Unlike v0.3, exact zero
norms are included, avoiding a selection discontinuity when a float32
representation shift introduces a tiny residual. This does not prove exact
finite-precision invariance or continuity at the antipodal seam.

The existing capped evidence-derived weights, uniform mixing, clipped
contribution bound, class evidence coverage and fallback are retained.
Unknown reference evidence and universally adverse evidence trigger clipped
uniform aggregation. Evidence uncertainty scores are descriptive, not
confidence guarantees. The direct contribution cap is not a proof of
Byzantine replacement sensitivity. Class counts and simulated client roles are
used only in diagnostics, not for server aggregation, except ordinary FedAvg's
sample counts and the count-weighted reference comparator. Coordinate median
uses the conventional midpoint for an even number of clients; reference
cosine-trust is a transparent reference-normalized control, **not** an exact
published FLTrust reproduction. The random fault has norm at most 2 and is
not adaptive. Simulators use classical hardware; no hardware speedup claim.

## Alert operating points

For logits z, benign index b, define attack score
logsumexp(z for attack classes) − z_b. Select the threshold independently for
each validation-selected model using only the benign calibration group scores
and design weights so strict score > threshold attains no more than the
requested empirical FPR. Ties are handled conservatively. Alerted examples
receive the highest-logit attack label; all others receive benign. Test the
frozen rule at 1% and 5%, alongside argmax classification. Report realized
calibration FPR and actual weighted test FPR, TPR, precision, false-alert
estimated count, rare recall and macro F1. No population risk or deployment
guarantee; if test FPR exceeds target, report it unmodified.

## Analysis and release

Report scenario/model/method means and individual seeds, paired deltas versus
FedAvg and primary per-seed averages, alongside diagnostic CSV and round
trajectories. Five training seeds reuse one outer split and one evaluation
sample; scenarios share data, so they are not independent replicates. Do not
pool rounds or cells as independent observations. This phase provides descriptive
external replication; freeze a separate inferential protocol before any
confirmatory claim. Preserve failures, matrix completeness, environment
versions, source hashes, partitions, and membership fingerprints. No raw
traffic, feature cache, memberships, environments or checkpoints in Git.
Aggregate JSON/CSV only, subject to review and provider conditions.

## Run on Windows
From the existing repository with a clean tracked working tree:
```powershell
git pull --ff-only origin main
.\RUN_V04.ps1 -TonCsv "E:\PHD\CYBERSECURITY\QFORT\data\downloads\NF-ToN-IoT-v2.csv" -CicCsv "E:\PHD\CYBERSECURITY\QFORT\data\downloads\NF-CSE-CIC-IDS2018-v2.csv"
```
Adjust paths to the actual extracted files. If both imports already exist,
run `.\RUN_V04.ps1`. The launcher validates dependencies/tests, executes the
synthetic gate, imports and qualifies both datasets before external training,
then runs, seals, stages and compresses each campaign. Reserve substantial disk
space for both raw copies, SQLite and cache; runtime depends on sample sizes
and hardware. CPU training may take many hours. Do not interrupt import/cache
writes. A failed qualification is a blocker, not a signal to weaken the design.
Resume a single dataset at completed experiment boundaries using the same
code commit and recorded environment:
```powershell
.\RUN_V04.ps1 -Datasets nf_ton_v2 -ResumePath "results/v04_nf_ton_v2_TIMESTAMP"
```
After reviewing staged files, commit only the matching
`published_results/v04_*` directories. Full local archives in `artifacts/`
include memberships and are for controlled audit, not public distribution.
The outputs explicitly remain publication-ineligible until independently
audited. The prior UNSW runs need not be repeated for this external phase.

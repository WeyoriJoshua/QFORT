# Q-FORT v0.6: frozen out-of-development acquisition validation
**Protocol freeze: 19 December 2026.** Prerequisite: v0.5 original records and
audit at `2f2641d772690428e72722cdc31693e3308917f8`.
The new source has not been examined by this implementation or used in prior
Q-FORT development. This is a source-level prospective protocol, not a
registered trial, independently retrained replication, or cross-site deployment.

## 1. Literature-driven scope and novelty boundary

The v0.5 experiment established reproducible archived metrics but not broad
superiority, reliable operational calibration or entanglement necessity.
The following literature motivates the locked comparisons rather than a
post-hoc search for an improvement:

- Sarhan, Layeghy and Portmann, *Towards a Standard Feature Set for Network
  Intrusion Detection System Datasets* (Mobile Networks and Applications),
  https://doi.org/10.1007/s11036-021-01843-0. Standardized NetFlow source
  features facilitate a matched evaluation, but capture populations differ.
- Yin et al., *Byzantine-Robust Distributed Learning: Towards Optimal
  Statistical Rates* (ICML 2018), https://proceedings.mlr.press/v80/yin18a.html.
  Coordinate median and trimmed mean are established robust controls, with
  assumptions that do not automatically hold under heterogeneous deep FL.
- Pillutla, Kakade and Harchaoui, *Robust Aggregation for Federated Learning*
  (IEEE Transactions on Signal Processing 2022),
  https://doi.org/10.1109/TSP.2022.3153135. Motivates a uniform-client
  geometric-median control. Our server-side Weiszfeld implementation does
  not reproduce the secure aggregation protocol or transfer its guarantees.
- Karimireddy, He and Jaggi, *Byzantine-Robust Learning on Heterogeneous
  Datasets via Bucketing* (ICLR 2022), https://openreview.net/forum?id=jXKKDEi5vJt.
  Heterogeneity-sensitive robustness is not novel by itself. A full
  bucketing method is not reproduced in this matrix.
- Zhan et al., *FedCEP: Class-aware federated learning for IIoT intrusion
  detection* (JNCA 2026), https://doi.org/10.1016/j.jnca.2026.104563.
  The paper explicitly studies rare-class degradation caused by clients
  lacking classes, using class-aware classifier aggregation and prototypes.
  We do not claim discovery of this phenomenon. Unlike methods transmitting
  class statistics, Q-FORT's mixing rule uses the server reference and
  sample-count anchor. A full FedCEP replication is not part of this matrix;
  this remains a comparative literature limitation.
- Wang et al., *Fedcompass: Federated Clustered and Periodic Aggregation
  Framework for Hybrid Classical-Quantum Models* (preprint 2026),
  https://arxiv.org/abs/2602.03052. Circular aggregation and quantum parameter
  periodicity are already studied. Include a circular FedAvg control; this
  does not reproduce Fedcompass's clustering or adaptive optimization.
- El Maouaki and Shafique, *Q-RAIL: A Reliability-Aware Framework for Quantum
  Federated Learning on Heterogeneous Noisy Hardware* (preprint 2026),
  https://arxiv.org/abs/2605.25783. Hardware-calibration reliability differs
  from incomplete labelled server reference support. No quantum-hardware
  noise evaluation is claimed here.
- Abdelhaliem et al., *Asymmetric class-conditional routing in a federated
  quantum mixture-of-experts improves imbalanced intrusion detection in edge
  industrial IoT networks* (Scientific Reports 2026, article in press),
  https://doi.org/10.1038/s41598-026-71421-5; accepted manuscript:
  https://www.nature.com/articles/s41598-026-71421-5_reference.pdf.
  FedQMoE-IDS evaluates UNSW-NB15, Edge-IIoTset and CIC-IDS2017, class-aware
  loss, sparse routing and selective aggregation. Its preprocessing removes
  duplicate feature vectors before splitting (see article preprocessing section); its dedicated security
  limitations explicitly state that the reported main experiments do not
  evaluate adversarial robustness or Byzantine aggregation. This better
  defines Q-FORT's distinct evaluation emphasis: retaining conflicting-label
  flow multiplicity and jointly measuring reference incompleteness, simulated
  update faults and false-alarm-constrained detection. The architecture and
  evaluation protocol differ; absolute accuracy is not directly comparable,
  and the complete FedQMoE-IDS model is not reproduced.

This is a focused novelty update, not a systematic literature review.
The candidate research contribution is the **matched, ambiguity-inclusive
reliability boundary benchmark** testing joint operational detection,
rare-class concentration, limited reference evidence, faulty client
updates, direct bounded influence and quantum/periodic controls. These
components are not individually novel. The test is whether the specific
trade-off and measurement protocol yield defensible evidence. Claims of
universal method superiority, quantum advantage, security, privacy
guarantees or theoretical Byzantine replacement robustness are excluded.

## 2. Independent acquisition source and data integrity

Use only NF-BoT-IoT-v2, a new source ancestry; do not re-run CIC, ToN, or
UNSW for confirmation. Official download:
https://rdm.uq.edu.au/files/b97fa3c0-ef9c-11ed-8007-832d3bc76ba8
(doi:10.48610/ec73920; overview:
https://staff.itee.uq.edu.au/marius/NIDS_datasets/).

Official counts: 37,763,497 original flows, including benign 135,037,
DDoS 18,331,847, DoS 16,673,183, reconnaissance 2,620,999 and theft 2,431.
Import verifies CSV row count, schema, SHA-256 observed fingerprint and
optional independently supplied expected SHA-256. Qualification checks
all exact class counts and finite numeric features. No official checksum
was available in the reviewed record; do not pass a self-computed digest
as publisher authentication. The publisher permits academic research with
citation and restricts commercial reuse; never redistribute raw records.

Reuse exactly the v0.5 16 numeric features, exact parsed float64 feature
group histograms, all flow multiplicities, disjoint outer roles, train-only
scaling, grouped client allocation and matched reference budgets. Retain
the same five scenarios and method-specific evidence budgets. Each group
is assigned to one outer role and one simulated client per seed. Exact
raw selected-feature grouping mitigates duplicate leakage but is not a
guarantee against correlated captures, sessions or float32 collisions.
No real client/site identifiers are available under this protocol; no
time/site-independent deployment claim. A different acquisition source
tests lock-before-access generalization of the protocol, not transfer of a
trained CIC/ToN model. Qualification failure stops the run; do not silently
change data, seeds, class accounting, eligibility or splitting.

## 3. Frozen matrix

- One new source; five prespecified training seeds 101,103,107,109,113;
  outer holdout seed 202703; same held-out test split for all training seeds.
- Ten simulated clients; 25 rounds, one local epoch, same v0.5 tuning rule
  and class caps. Population calibration/test cap is increased to 4096
  distinct pairs per class, based on precision considerations, not results.
- Four matched architectures: MLP, classical periodic, entangled VQC,
  non-entangled VQC. CPU simulation, no quantum-hardware claim.
- Five scenarios: non-IID clean; concentrated clean; concentrated missing
  reference class; reverse-sign faulty updates with missing evidence
  (20% clients); bounded random update fault with missing evidence
  (40% clients). The faults are stylized update stress tests, not real
  network attack procedures or exhaustive adaptive adversaries.
- Nine aggregation methods: FedAvg, coordinate median, reference,
  fixed Q-FORT, adaptive Q-FORT (unchanged from v0.5); fixed 40%-per-tail
  coordinate trimmed mean (trim=floor(0.4*n), prespecified upper fault
  fraction, no oracle fault identities); uniform-client smoothed geometric
  median (100 Weiszfeld steps, epsilon=1e-8); sample-weighted circular
  FedAvg (circular mean angular offsets; zero resultant -> zero
  displacement; ordinary linear mean otherwise); capped and clipped
  sample-anchor tangent update with no reference evidence.
- No new algorithm is fitted or chosen after seeing this source. Exactly
  900 runs / 22,500 federated rounds; synthetic smoke is 180 runs / 360
  rounds and is never published as scientific evidence. Training
  hyperparameters and checkpoint selection use training/validation only;
  reference weighting uses only server reference; calibration thresholds
  use only calibration scores. Do not inspect partial test results to alter
  the protocol. The launcher prints keys rather than test metrics.

The anchor ablation tests whether reference adaptation offers benefit
beyond geometry, clipping and the capped sample anchor alone. The circular
control tests whether the periodic representation treatment alone explains
a result. Direct contribution bounds are proven only for the prescribed
bounded mixture of submitted/clipped updates; not arbitrary replacement
sensitivity, specialist accuracy, privacy or attack immunity. The reference,
median and other controls may fail; preserve those outcomes equally.

## 4. Locked decision and operational sensitivity

Primary outcomes: (1) flow-weighted multiclass macro F1 and rare recall;
(2) joint realized FPR and binary TPR at the frozen 1% calibration target;
(3) rare and concentrated-target recall at that operating threshold.
Report every matched contrast of adaptive Q-FORT against all controls,
every scenario, every architecture and all seed-average directions.
A TPR gain alone with increased actual FPR or decreased rare recall is not
a uniformly favorable detection trade-off. The primary evaluation uses
weighted group-label pair estimates and exact class-mass poststratification,
not original deployment prevalence.

A prespecified **illustrative benchmark** joint gate is realized FPR <=1%,
TPR >=80%, and rare-class recall >=50%, evaluated per cell. These thresholds
are not a real deployment service-level requirement or an inferred industry
standard. Report proportions meeting each constraint and joint gate across
all cells, with no selection/filtering of noncompliant test outcomes. Also
report 5% calibration-target operating points, pAUC, confusion matrices,
ambiguity strata, group-balanced estimates and simulated payload/CPU costs.
A separate matched contrast marks favorable detection trade-offs only if
FPR <=1%, higher TPR, nondecreasing rare recall and nonincreased FPR.

Sensitivity: at the identical frozen thresholds, report flow-weighted,
group-balanced, consistent-only and ambiguity-only views (unsupported
classes/rates absent); standardized expected precision at hypothetical
attack priors 1%, 10%, 50% using pi*TPR/(pi*TPR+(1-pi)*FPR).
These are estimand and prior-shift stress analyses assuming stable class-
conditional event rates, not demonstrated time/site covariate shift or
future false-positive guarantees. Report realized FPR even if conservative
calibration yields essentially no detection. Do not retune using test
outcomes.

The five training seeds share outer data and cells share clients and
samples; inferential independence is not present. Report descriptive
paired differences, not a significance test pooling rounds or pretending
there are 900 independent datasets. One new corpus is evidence of
out-of-development acquisition replication, not a universal claim.
Publication eligibility remains false until scientific review,
independent training reproduction and comparative literature assessment.

## 5. Execution and reproducibility

On Windows in the existing repository:
```powershell
git pull --ff-only origin main
.\RUN_V06.ps1 -BotCsv "E:\path\to\NF-BoT-IoT-v2.csv"
```
Reuse the dedicated environment and existing dependencies. Download via
the official record, extract the CSV and supply its actual path. If a
trusted publisher digest is independently available, use -BotSha256.
Launcher runs tests, 180-run synthetic preflight, qualification and the
900-run matrix, audits reconstructed scores/partitions/rounds, stages
aggregate-only results and creates a local SHA-256 ZIP. The entire flow
uses one command. No network dependency for training after installation and
import. Data caching requires enough disk for the original distribution,
temporary SQLite tables and derived arrays; full training requires
substantial CPU time. Actual runtime is unmeasured until execution.
Resume only using the same unchanged committed code and dependencies:
```powershell
.\RUN_V06.ps1 -ResumePath "results/v06_nf_bot_v2_TIMESTAMP"
```
If a completed run was sealed, audit and publishing can be repeated without
training. Commit only the staged external `published_results/v06_nf_bot_v2_*`
directory. Private per-group scores and membership arrays are required for
local verification but must not be pushed. The audit independently
reconstructs archived scores, not original logits or training trajectories
from raw features.

Historical v0.5 entry points retain their defaults. v0.6 uses the same
execution and reconstruction implementation through explicit versioned
parameters to avoid copying the experiment engine.

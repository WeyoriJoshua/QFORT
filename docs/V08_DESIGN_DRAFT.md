# v0.8 design draft — not a frozen training protocol

Parent evidence: v0.7 source lock 86926a67a6515ff29b04a9357a0481f1c803500e.
Preserve historical versions. No new empirical claims.

Primary question: does target-class reference coverage modify the effect of
specialist concentration on class-specific predictive loss and calibrated recall?
Proposed concentration shares .1,.4,.7,1; reference retention 0,.25,.5,1;
clean and 20% stylized faults; ten seeds; 25 rounds. Actual grouped allocation,
client sizes, class totals, reference budget and realized concentration must
be audited before training. Keep specialist honest in primary fault contrast.
Use disjoint evaluation data and fixed calibration rules. Existing datasets
are development sources for this new protocol, not untouched confirmation.

BOBA (Bao, Wu, He, AISTATS 2024, https://proceedings.mlr.press/v238/bao24a.html)
already addresses selection bias under label skew. Its FedSGD formulation
and class-specific reference gradients require separate eligibility checks.
For eight classes, ten clients and two faults, n-2f=6 < 8, so the full
seven-dimensional simplex spanning condition cannot hold. Missing class
reference also precludes its ordinary class-gradient construction. Do not
silently impute missing class gradients or transfer convergence guarantees.
FLTrust (Cao et al., NDSS 2021, https://arxiv.org/abs/2012.13995) is a
reference-dependent comparator. Verify local/server training budgets and
zero-score behavior before integrating.

Initial diagnostic module implements finite-distribution TV and bounded
score separation, normalized class concentration, and a fixed-weight
specialist-removal intervention. These are established mathematical tools,
not novel theorems. The intervention is conditional on realized updates and
weights, not a full retraining or recomputed aggregation counterfactual.

Pending: corpus and allocation qualification, remaining baseline provenance,
runtime pilot, seed and contrast freeze, integration, tests and archive audit.
Do not launch a full training campaign from this draft.

# Integration gates (development)
Role membership must be disjoint by feature group. The current row allocator
is eligible only for a training sample containing at most one row per group.
This guard does not construct a group-atomic partition or resolve conflicting
labels; selection of group representatives changes the estimand and must be
specified before training. Group IDs must come from a verified common feature
identity mapping, not independently numbered role pools.

Fixed-mixture removal evaluates target-class cross entropy on the same held-out
population for base plus full and excluded steps. Use actual effective update
terms (including any norm adjustment); nonlinear aggregators require a
separate intervention. Do not use evaluation loss to tune the defense.

Seed bootstrap summaries require prealigned independent training seeds,
not individual rounds or factorial cells. Intervals are conditional on the
fixed corpus and split, not evidence of cross-corpus generalization. Ten
seeds may give unstable percentile intervals. No hypothesis tests supplied.

These primitives are not an integrated runner. Real data eligibility,
baseline fidelity, exact representation interventions, runtime, full test
execution and protocol freeze remain outstanding.

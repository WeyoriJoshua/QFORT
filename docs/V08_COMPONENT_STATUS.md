# Component status — development only

The v0.8 row-level allocation primitives fix client sizes and global class
counts. Non-target class composition is randomized, not exactly matched.
The reference candidate pool must be role-disjoint; nested target prefixes
are exchanged for non-target prefixes at fixed budget. Replacement composition
is part of the intervention, not a pure isolated effect of target count.
Feature-group atomicity, realized concentration and class eligibility require
qualification before real training. Do not use these primitives on duplicated
group rows without additional safeguards.

The FLTrust-style kernel implements positive cosine weighting and reference
norm normalization (Cao et al., NDSS 2021). Zero reference or zero total
positive score produces a no-op by explicit local convention. This is not
a verified end-to-end reproduction; server optimizer and budget, client
training and source parity remain pending. Its coefficients apply to
norm-adjusted updates, not original updates; do not interpret them as
unmodified sample support or direct influence.

No runner, real-data qualification, frozen protocol or empirical result
is supplied by this commit.

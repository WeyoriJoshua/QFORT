# Candidate training engine
MLP-only fixed-final-round engine reuses v0.7 SGD and historical aggregation.
FLTrust-style server uses one local SGD epoch on the fixed reference budget;
this is a local-displacement adaptation, not a faithful published reproduction.
Reverse-sign faults, specialist index zero protected. Removal diagnostics use
validation data, fixed effective terms, and verify mixture reconstruction.
Median has no fixed mixture diagnostic. No-op or sole-weight cases may be
undefined. The transformed-role guard fits scaling on training only and
rejects exact float32 collisions within and across supplied roles.
It audits selected arrays, not unsupplied source populations.
Tests are written, not executed. Synthetic training test reuses arrays solely
for API verification; it is not a leakage-free scientific experiment.
No campaign runner, operational evaluation, resume or protocol freeze yet.

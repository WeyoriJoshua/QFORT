# Data-only candidate qualification
Reuse verified v0.6/v0.7 stores and historical outer split seeds.
Candidate estimand is uniform consistent feature groups, not flow-weighted
risk or the conflict-inclusive historical benchmark. Exclusion of conflicting
groups must be reported; historical results are not directly comparable.
Target is rarest nonbenign consistent-group class in training, ties by class
index. Candidate caps: 100 target and 1000 per other training class; reference
candidate 40 target and 100 per other class; reference budget 300. Ten fixed
candidate seeds. No adaptive cap reduction. These are feasibility proposals,
not a frozen training protocol. Check sampled train/reference float32
collisions; full scaled cross-role checks and holdout eligibility pending.
Existing cache verification may take time; absent cache may trigger expensive
rebuilding. Do not delete caches. No training, performance metrics or
publication qualification is performed.

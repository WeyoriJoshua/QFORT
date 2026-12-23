# v0.9A candidate centralized learnability qualification
Reuse v0.8 pure-group training budgets, split, scaler and fixed holdouts.
Seven methods: CE, inverse-frequency weighted CE, focal gamma 2,
balanced softmax, post-hoc logit adjustment tau 1, inverse-frequency
replacement sampling, HGB. Neural SGD batch 128, LR .03/.1, 25 epochs;
HGB 100 iterations, leaves 15/31. Select by equal-weight validation macro
F1 and target recall, ties first candidate. Calibration and test only after
selection within each method. Two corpora, ten seeds, 140 selected models
and 280 candidate fits. Pilot one seed, two neural epochs, HGB unchanged.
Class-capped group estimand, not natural prevalence. Centralized training
is a reference, not a theoretical upper bound. No Byzantine or quantum
claim. No test-based tuning. Candidate pilot must be reviewed before full.
No private prediction arrays saved yet; seal verifies file integrity only.
No resume; fresh output required. Full launcher checks pilot seal presence,
not scientific qualification. New code requires local execution.

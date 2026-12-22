# Candidate campaign engine
720 distinct cells per corpus, 960 logical cells; FedAvg reference-independent
reuse is declared rather than duplicating observations. Fixed final round,
LR .03, fixed holdout seed 202608, up to 4096 consistent groups per class in
each evaluation role. Evaluation is unweighted on the selected class-capped
sample, not natural prevalence or full-population risk. Calibration uses
strict score > threshold at empirical 1% and 5% benign FPR. No test tuning.
Cell JSON and separate digest enable cell-boundary recovery; interrupted
unsealed cells are rerun. Sealed runs verify inventory. Caller must bind
verified source, commit and environment in identity; this is not yet a
standalone launcher or independent audit. No prediction archive or metric
recomputation audit yet. Tests not executed. Real-data transformed collision
qualification, baseline fidelity, representation diagnostics and runtime
pilot remain pending. Do not launch the full campaign yet.

# v0.9A evidence schema 2
Unchanged learning grid. New audited_pilot and audited_full directories
preserve schema 1 pilots. Resume requires identical source, commit, packages,
platform and design; completed cells require both hashes. Incomplete cells
are retrained. Single writer only. Private NPZ files are never exported.
Audit recomputes selected model metrics using the same implementation,
not independent retraining. Candidate selection is checked against stored
validation summaries, not candidate prediction arrays. Target AP uses
softmax target probability and is not trapezoidal PR-AUC. Class-capped
population; no natural-prevalence claim. Gate is evaluated at nominal 1%
calibration FPR, with test FPR <=1%, TPR >=80%, target recall >=50%.
Paired bootstrap comparisons against CE are descriptive, conditional on
fixed holdouts, unadjusted for multiplicity. Export requires full audit.
Pilot audit is engineering qualification, not a performance gate.
Manifest source metadata must be reviewed before external publication.

# Private prediction evidence
Each cell now stores compressed calibration/test logits and labels, bound to
the cell checkpoint by SHA-256. The audit recomputes metrics using the same
historical evaluation implementation, not an independently implemented metric
library or independent retraining. Keep these arrays private. Old candidate
checkpoint formats are incompatible. Provenance helper records tracked-clean
Git commit, installed package versions, Python/platform and supplied source
metadata; it does not independently verify that metadata. No full launcher
or pilot yet. Test execution pending. Storage demand must be measured.

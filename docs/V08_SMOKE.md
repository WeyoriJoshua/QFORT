# Synthetic integration gate
Run RUN_V08_SMOKE.ps1 in the existing environment. This executes only v0.8
unit tests and a 64-cell deterministic synthetic softmax regression matrix:
4 concentration levels x 4 reference levels x 2 fault counts x 2 methods.
Three single-gradient rounds per cell. Reverse-sign faults; specialist honest.
FLTrust-style kernel is not a faithful full algorithm reproduction.
Removal uses effective norm-adjusted terms and skips undefined renormalization.
Synthetic group IDs are unique by construction; no real-data leakage claim.
No real datasets, GPU, quantum circuits, test-based tuning, or archive sealing.
This is a software integration gate, not a frozen scientific protocol.

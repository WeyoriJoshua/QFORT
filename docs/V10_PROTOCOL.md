# Integrated v1.0 initial campaign
Targeted grid, two primary corpora, ten seeds, 25 rounds, fixed LR .03.
Pilot one seed and one round. Oracle allocation uses global class counts,
not privacy-preserving, maximizes target exposure up to uniform target
budget then minimizes absolute global exposure deviations. Structural
absence is respected. No claim of novel optimization theorem.
Reference-aligned attack is privileged reference copying, not a fully
optimized adaptive attack. Replacement is negative tenfold displacement,
not a faithful targeted model replacement attack. Krum/Multi-Krum use
known fault count and exclude infeasible configurations. FLTrust-style
is local SGD adaptation. Quantum comparisons are simulated and not
capacity-matched by this release. FedAvg quantum uses raw deltas.
No independent reproduction, external new corpora, BOBA, Bulyan,
SCAFFOLD, FedProx, class-conditioned gradient normalization, or empirical
trust-identifiability experiment is implemented here. Historical results
are not merged automatically. Fixed LR and extreme shares chosen for
computational scope; no test-driven selection. This is an initial
integrated campaign, not final scientific qualification. Audit uses same
evaluator; aggregate excludes private predictions. No concurrent writers.

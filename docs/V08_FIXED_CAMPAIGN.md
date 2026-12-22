# Fixed candidate campaign following the successful engineering pilot
Primary design unchanged: two historical corpora, ten seeds, ten clients,
25 rounds, MLP, LR .03, one local SGD epoch, 100 target groups, 1000 per
other class, fixed reference budget 300, target reference counts 0/10/20/40,
specialist shares .1/.4/.7/1, zero or two sign-reversing clients excluding
the specialist. Fixed class-capped consistent-group evaluation, no natural
traffic prevalence claim. No test-based selection. Pilot results were seen;
this is prospective execution of a fixed design, not blind preregistration.
Add coordinate median and geometric median as reference-independent controls.
FLTrust-style uses local SGD displacements and explicit zero-score no-op;
not a faithful published FLTrust reproduction. BOBA/GAS not implemented;
no claim of comprehensive contemporary baseline coverage.
Primary estimand: per-corpus per-fault target-loss extreme interaction,
and paired adaptive minus FLTrust-style interaction across seeds.
Report absolute target loss, macro F1, calibrated recall, FPR/TPR, specialist
weight and effective contribution, fixed-weight validation removal effects.
Nonlinear methods without weights have unavailable mixture diagnostics.
Bootstrap seed intervals conditional on fixed holdout; descriptive, no
multiplicity-adjusted significance claims. FedAvg/median/geomedian reference
interactions zero by construction, not evidence of preservation.
Full design: 880 distinct cells per corpus, 1760 total, 44000 rounds.
Controls pilot: 16 cells per corpus, 2 rounds, seed 101. Run Controls before
Full. Preserve original pilot directories. Full output paths support resume
with exact manifest match. Explicit interruption recovery test still pending.
Export uses allowlisted aggregate files after private audit; manifest may
contain local source paths and must be reviewed before public release.
Publication eligibility remains false pending scientific review.
New changes not executed by authoring agent.

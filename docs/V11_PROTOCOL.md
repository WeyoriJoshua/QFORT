# Supplementary clean qualification
Two historical corpora, 10 seeds, 4 concentration levels, 6 objectives,
3 optimizers, 1440 selected cells and 2880 candidate fits, 25 rounds.
Pilot 72 cells per corpus, two rounds. Validation utility mean macro F1
and target recall, first candidate wins ties. Test not used for selection.
FedProx mu=.1, SCAFFOLD option II full participation equal client sizes.
Global prior sampling uses inverse global class frequency within each
client, normalized locally; oracle uses global support LP. Both privileged.
FedLC-style count-floor margin tau=1 is an adaptation, not a faithful
published reproduction. No BalanceFL or BOBA implementation, no new
Byzantine experiments, no independent retraining. These remain explicit
gaps. Bootstrap intervals conditional on shared holdout. Audit recomputes
selected predictions with same evaluator, checks recorded validation
selection but does not recompute candidate validation predictions.
No claim of publication eligibility. Export comparisons use CE within
optimizer, oracle versus local sampling, and CE optimizer versus FedAvg.

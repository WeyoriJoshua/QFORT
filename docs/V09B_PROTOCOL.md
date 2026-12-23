# Clean federated specialist learning
Two corpora, ten seeds, four specialist shares, four local objectives,
FedAvg versus serial client-batch SGD. 320 federated and 320 serial
selected cells; 1280 candidate fits. Pilot one seed, two rounds, 64
selected cells total. Full 25 rounds, batch 128, LR .03/.1, same validation
utility as v0.9A. Serial control processes the identical client batches
in fixed client order without resetting weights; same sample exposures
and gradient evaluations, not equivalent to pooled shuffled SGD.
Learning rates selected separately, so selected-model contrasts include
tuning effects. Local counts only; weighted CE batch-normalized inverse
frequency, sampling with replacement among observed classes, Balanced
Softmax variant floors absent counts at one. No global class histogram.
No Byzantine clients. No reference training. Other class composition
varies with partition; not a pure intervention on target concentration.
Audit checks recorded exposures and steps, selected prediction metrics,
not independent retraining or candidate predictions. Conditional paired
bootstrap intervals descriptive. Existing holdouts previously examined.
Private scores excluded from export. No claim of privacy guarantee.

# Observation-based trust limitation
For probability measures P_H,P_B and measurable T in [0,1], layer cake
gives E_H T-E_B T = integral_0^1 [P_H(T>t)-P_B(T>t)] dt <= TV(P_H,P_B).
Thus expected honest acceptance >= eta and malicious acceptance <= epsilon
require eta-epsilon <= TV. Equal observable distributions imply eta<=epsilon.
This is an application of established total variation duality, not a new
general theorem. Acceptance is not normalized aggregation weight or actual
predictive influence; joint context must be included in the observable.
v0.8 factorial interactions do not estimate TV or prove indistinguishability.
Novelty relative to label-skew-aware aggregation remains to be verified.

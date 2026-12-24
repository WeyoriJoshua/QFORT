# Experimental components

FedLC finite positive count margin: logits minus tau times count to power -1/4. Absent classes deliberately rejected pending an explicitly qualified policy. Source: https://proceedings.mlr.press/v162/zhang22p.html .

Experimental affine-subspace aggregation: reference initialization, iterative trimmed affine PCA, projected barycentric coefficients, threshold selection with minimum n-f retained. Source: https://proceedings.mlr.press/v238/bao24a.html . Independent implementation, not a certified reproduction; rank failures raise rather than silently substitute another method. Numerical thresholds, tie handling and iteration limit are implementation decisions. No theoretical guarantee claimed.

BalanceFL and real-data integration are not implemented. Test only; no campaign results.

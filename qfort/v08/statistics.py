"""Descriptive matched contrasts; seed resampling is conditional on the corpus."""
import numpy as np


def paired_summary(a,b,seed=202608,draws=10000):
    """Inputs must already be aligned, one scalar per independent training seed."""
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim != 1 or a.shape != b.shape or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all() or draws<100:
        raise ValueError("Require matched finite seed summaries")
    d=a-b
    rng=np.random.default_rng(seed)
    boot=np.array([d[rng.integers(len(d),size=len(d))].mean() for _ in range(draws)])
    lo,hi=np.quantile(boot,[.025,.975])
    return {"n_seeds":len(d),"mean_difference":float(d.mean()),"seed_sd":float(d.std(ddof=1)),"bootstrap_percentile_95":[float(lo),float(hi)],"seed_differences":d.tolist()}

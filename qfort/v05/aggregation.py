"""Reference-adaptive, capped sample-anchor tangent aggregation.

The anchor protects a fraction of capped sample-proportional mass, not class
identity, recall, privacy or Byzantine replacement sensitivity.
"""
import numpy as np

from qfort.v03.aggregation import Config, capped_probability, evidence, wrap
from qfort.v04.aggregation import aggregate as v04_aggregate

MAX_BLEND=.5
METHODS=("fedavg","median","reference","qfort","qfort_adaptive")


def aggregate(updates,periodic,counts,ev,method="qfort_adaptive",config=Config()):
    if method not in METHODS:
        raise ValueError("Unknown method")
    if method!="qfort_adaptive":
        step,log=v04_aggregate(updates,periodic,counts,ev,method,config)
        log.update(anchor_weights=None,reference_reliability=None,blend=None,min_anchor_ratio=None)
        return step,log
    # Reuse the precisely versioned legacy tangent/evidence rule, including
    # missing/adverse detection. Its result is the candidate evidence weight.
    _,legacy=v04_aggregate(updates,periodic,counts,ev,"qfort",config)
    d=np.asarray(updates,dtype=np.float64).copy()
    d[:,np.asarray(periodic,dtype=bool)]=wrap(d[:,np.asarray(periodic,dtype=bool)])
    n=len(d);cap=min(1.,config.cap_multiplier/n)
    anchor=capped_probability(np.asarray(counts,dtype=float),cap)
    # Known reference support only. Missing or under-supported class contributes
    # zero to reliability; no client-private class counts enter this rule.
    if not ev or any(not e.get("class_evidence") for e in ev):
        raise ValueError("Expected class support evidence")
    quality=float(np.mean([np.mean([r["n"]/(r["n"]+config.prior_groups) if r["n"]>=3 else 0.
                                   for r in e["class_evidence"]]) for e in ev]))
    if not 0<=quality<=1:
        raise ValueError("Invalid reference reliability")
    blend=0. if legacy["fallback"] else MAX_BLEND*quality**2
    weights=(1-blend)*anchor+blend*np.asarray(legacy["weights"],dtype=float)
    norms=np.asarray(legacy["raw_norms"]);scales=np.asarray(legacy["clip_scales"])
    terms=weights*norms*scales;step=weights@(d*scales[:,None])
    radius=legacy["radius"];bound=cap*radius
    if (not np.isclose(weights.sum(),1,atol=1e-12) or
        (weights>cap+1e-12).any() or (weights<(1-blend)*anchor-1e-12).any() or
        terms.max()>bound+1e-10 or np.linalg.norm(step)>radius+1e-10):
        raise ArithmeticError("Adaptive aggregation bound failure")
    log=dict(legacy,weights=weights.tolist(),contribution_norms=terms.tolist(),
             step_norm=float(np.linalg.norm(step)),zero_step=bool(np.linalg.norm(step)<=1e-12),
             max_weight=float(weights.max()),effective_clients=float(1/(weights@weights)),
             anchor_weights=anchor.tolist(),reference_reliability=quality,blend=float(blend),
             min_anchor_ratio=float(np.min(weights/anchor)))
    return step,log

"""Numerically stable tangent aggregation and diagnostic reference controls."""
import numpy as np
from qfort.v03.aggregation import Config, evidence, wrap, capped_probability

METHODS=("qfort","qfort_uniform","qfort_no_specialist","qfort_euclidean",
         "fedavg","median","trimmed","reference","cosine_trust")


def aggregate(updates, periodic, counts, ev, method="qfort", config=Config(), root=None):
    """Return update and audit record. Root is a server reference-only vector.

    All-norm median (including zeros) fixes the v0.3 discontinuity caused by
    selecting positive norms only. Coordinate seam and finite precision remain.
    The cosine comparator is a reference-normalized trust control, not an
    assertion of a complete published FLTrust implementation.
    """
    if method not in METHODS:
        raise ValueError(method)
    d=np.asarray(updates,dtype=np.float64).copy()
    p=np.asarray(periodic,dtype=bool)
    counts=np.asarray(counts,dtype=np.float64)
    if d.ndim!=2 or not len(d) or p.shape!=(d.shape[1],) or counts.shape!=(len(d),):
        raise ValueError("Invalid aggregation shape")
    if not np.isfinite(d).all() or not np.isfinite(counts).all() or (counts<=0).any() or len(ev)!=len(d):
        raise ValueError("Invalid aggregation inputs")
    n=len(d); geom=method.startswith("qfort") and method!="qfort_euclidean"
    if geom:
        d[:,p]=wrap(d[:,p])
    norms=np.linalg.norm(d,axis=1)
    radius=float(np.clip(config.radius_multiplier*np.median(norms),config.radius_floor,config.radius_ceiling))
    fallback=False; reason=None; bound=None; scales=np.ones(n); weights=None
    if method.startswith("qfort"):
        scales=np.minimum(1.,radius/np.maximum(norms,1e-30))
        specialist=method!="qfort_no_specialist"
        scores=np.array([e["coverage"]*(e["mean"]-
            (max(0.,-e["upper"]) if e["upper"] is not None else 0.)+
            (e["specialist"] if specialist else 0.)) for e in ev])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite evidence")
        unknown=all(e["upper"] is None for e in ev)
        adverse=all(e["upper"] is None or
                    (e["upper"]<0 and (not specialist or e["specialist"]<=0)) for e in ev)
        fallback=method!="qfort_uniform" and (unknown or adverse)
        reason=("unknown" if unknown else "adverse") if fallback else None
        cap=min(1.,config.cap_multiplier/n)
        if fallback or method=="qfort_uniform":
            weights=np.full(n,1/n)
        else:
            z=np.clip(config.temperature*scores,-6,6); q=capped_probability(np.exp(z-z.max()),cap)
            weights=(1-config.uniform_mix)*q+config.uniform_mix/n
        bound=cap*radius
    elif method=="fedavg":
        weights=counts/counts.sum()
    elif method=="reference":
        u=np.array([e["mean"] for e in ev])
        z=np.log(counts)+np.clip(5*u,-10,10)
        weights=np.exp(z-z.max());weights/=weights.sum()
    elif method=="cosine_trust":
        r=np.asarray(root,dtype=np.float64) if root is not None else np.zeros(d.shape[1])
        if r.shape!=(d.shape[1],) or not np.isfinite(r).all():
            raise ValueError("Invalid reference update")
        rn=float(np.linalg.norm(r))
        similarity=np.maximum(0.,(d@r)/np.maximum(norms*rn,1e-30))
        if rn<=1e-12 or similarity.sum()<=1e-12:
            # Explicitly declare no usable root; use clipped uniform update.
            fallback=True;reason="root_unavailable"
            weights=np.full(n,1/n);scales=np.minimum(1.,radius/np.maximum(norms,1e-30))
        else:
            weights=similarity/similarity.sum()
            scales=np.divide(rn,norms,out=np.zeros_like(norms),where=norms>1e-12)
    if weights is not None:
        terms=weights*norms*scales; step=weights@(d*scales[:,None])
    elif method=="median":
        step=np.median(d,axis=0);terms=None
    else:
        trim=int(np.floor(.2*n))
        if 2*trim>=n:
            raise ValueError("Invalid trim size")
        step=np.sort(d,axis=0)[trim:n-trim].mean(0);terms=None
    if bound is not None and (terms.max()>bound+1e-10 or np.linalg.norm(step)>radius+1e-10):
        raise ArithmeticError("Q-FORT direct bound failed")
    return step,dict(weights=None if weights is None else weights.tolist(),
        contribution_norms=None if terms is None else terms.tolist(),radius=radius,
        raw_norms=norms.tolist(),clip_scales=scales.tolist(),
        max_direct_bound=bound,fallback=bool(fallback),fallback_reason=reason,
        step_norm=float(np.linalg.norm(step)),zero_step=bool(np.linalg.norm(step)<=1e-12),
        max_weight=None if weights is None else float(weights.max()),
        effective_clients=None if weights is None else float(1/(weights@weights)))

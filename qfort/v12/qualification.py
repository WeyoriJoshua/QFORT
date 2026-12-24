import numpy as np

def affine_diagnostics(vectors, rtol=1e-8):
    x=np.asarray(vectors,dtype=np.float64)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Expected finite matrix with at least two rows")
    s=np.linalg.svd(x-x.mean(0),compute_uv=False)
    rank=int(np.sum(s>rtol*s[0])) if s[0]>0 else 0
    return {"rank":rank,"singular_values":s.tolist()}

def boba_preflight(n,f,reference_counts,reference_gradients):
    counts=np.asarray(reference_counts)
    g=np.asarray(reference_gradients)
    if counts.ndim!=1 or len(counts)<2 or g.ndim!=2 or len(g)!=len(counts):
        raise ValueError("Reference dimensions mismatch")
    if not 0<=f<n or not np.isfinite(counts).all() or (counts<0).any():
        raise ValueError("Invalid fault budget or counts")
    d=affine_diagnostics(g)
    checks={"client_dimension":n-2*f>=len(counts),
            "reference_coverage":bool((counts>0).all()),
            "reference_rank":d["rank"]==len(counts)-1}
    return {"checks":checks,"necessary_checks_pass":all(checks.values()),
            "reference":d,"theoretical_guarantee":False}

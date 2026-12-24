"""Independent experimental affine-subspace aggregator; not fidelity-qualified."""
import numpy as np
from .qualification import boba_preflight

def aggregate(updates, reference, counts, faults, pmin=-0.1, iterations=20):
    x=np.asarray(updates,dtype=np.float64)
    g=np.asarray(reference,dtype=np.float64)
    if x.ndim!=2 or g.ndim!=2 or x.shape[1]!=g.shape[1] or not np.isfinite(x).all() or iterations<1:
        raise ValueError("Invalid updates or iterations")
    pre=boba_preflight(len(x),faults,counts,g)
    if not pre["necessary_checks_pass"]:
        raise ValueError("Necessary preflight checks failed")
    dim=len(g)-1
    keep=len(x)-faults
    fit=g
    previous=None
    for _ in range(iterations):
        center=fit.mean(0)
        _,s,v=np.linalg.svd(fit-center,full_matrices=False)
        if s[dim-1]<=1e-8*s[0]:
            raise ValueError("Rank-deficient fitted subspace")
        basis=v[:dim].T
        latent=(x-center)@basis
        residual=np.sum(((x-center)-latent@basis.T)**2,axis=1)
        selected=np.sort(np.argsort(residual,kind="stable")[:keep])
        if previous is not None and np.array_equal(selected,previous):
            break
        previous=selected
        fit=x[selected]
    center=fit.mean(0)
    _,s,v=np.linalg.svd(fit-center,full_matrices=False)
    if s[dim-1]<=1e-8*s[0]:
        raise ValueError("Rank-deficient final subspace")
    basis=v[:dim].T
    latent=(x-center)@basis
    vertices=np.column_stack(((g-center)@basis,np.ones(len(g))))
    if np.linalg.matrix_rank(vertices)<len(g):
        raise ValueError("Projected reference simplex is singular")
    coefficients=np.linalg.solve(vertices.T,np.column_stack((latent,np.ones(len(x)))).T).T
    scores=coefficients.min(1)
    accepted=np.flatnonzero(scores>=pmin)
    if len(accepted)<keep:
        accepted=np.argsort(-scores,kind="stable")[:keep]
    return center+latent[accepted].mean(0)@basis.T, {"accepted":accepted.tolist(),"minimum_coefficients":scores.tolist(),"preflight":pre}

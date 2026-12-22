"""FLTrust-style vector kernel; not a complete reproduction of FLTrust."""
import numpy as np


def fltrust_step(updates, reference):
    """Positive cosine weighting and reference-norm normalization.
    Explicit local policy: zero reference or all-zero trust gives no update.
    Returns step and normalized coefficients on norm-adjusted updates.
    """
    u,r = np.asarray(updates,dtype=float),np.asarray(reference,dtype=float)
    if u.ndim != 2 or not len(u) or r.shape != (u.shape[1],) or not np.isfinite(u).all() or not np.isfinite(r).all():
        raise ValueError("Invalid update/reference vectors")
    nr = np.linalg.norm(r)
    nu = np.linalg.norm(u,axis=1)
    if not np.isfinite(nr) or not np.isfinite(nu).all():
        raise ValueError("Nonfinite norm")
    if nr == 0:
        return np.zeros_like(r),np.zeros(len(u))
    unit = np.divide(u,nu[:,None],out=np.zeros_like(u),where=nu[:,None]>0)
    scores = np.maximum(0,np.clip(unit @ (r/nr),-1,1))
    if scores.sum() == 0:
        return np.zeros_like(r),np.zeros(len(u))
    w = scores/scores.sum()
    return nr*(w @ unit),w

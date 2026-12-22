"""Finite-distribution and fixed-mixture diagnostics."""
import numpy as np


def _prob(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected finite nonnegative vector")
    if not np.isclose(x.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError("Expected normalized probability vector")
    return x / x.sum()


def total_variation(p, q):
    p, q = _prob(p), _prob(q)
    if p.shape != q.shape:
        raise ValueError("Common support required")
    return float(.5 * np.abs(p-q).sum())


def trust_gap(p, q, score):
    p, q = _prob(p), _prob(q)
    t = np.asarray(score, dtype=float)
    if p.shape != q.shape or t.shape != p.shape or not np.isfinite(t).all() or ((t < 0) | (t > 1)).any():
        raise ValueError("Common support and bounded scores required")
    return float(abs((p-q) @ t))


def concentration(counts):
    x = np.asarray(counts, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or (x < 0).any() or not np.isfinite(x.sum()) or x.sum() <= 0:
        raise ValueError("Positive finite total over at least two clients required")
    p = x/x.sum()
    return float(np.clip((len(x)*(p@p)-1)/(len(x)-1), 0, 1))


def specialist_removal(updates, weights, specialist):
    """Return full and excluded steps, holding submitted terms fixed."""
    u, w = np.asarray(updates, dtype=float), _prob(weights)
    if u.ndim != 2 or len(u) != len(w) or not np.isfinite(u).all():
        raise ValueError("Finite aligned update matrix required")
    if not isinstance(specialist, (int, np.integer)) or not 0 <= specialist < len(w):
        raise ValueError("Invalid specialist index")
    remaining = w.copy()
    remaining[specialist] = 0.
    if remaining.sum() <= 0:
        raise ValueError("No remaining positive weight")
    return w @ u, (remaining/remaining.sum()) @ u

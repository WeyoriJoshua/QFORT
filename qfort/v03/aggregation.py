"""Bounded tangent aggregation with descriptive, class-conditional evidence.

No latent client labels, private class counts, validation/test data, or oracle
roles enter the aggregator. Bounds are on direct weighted contributions, not
adversarial replacement sensitivity of the data-dependent weighting rule.
"""
from dataclasses import dataclass
import numpy as np

METHODS = ("qfort", "qfort_no_specialist", "qfort_uniform",
           "qfort_no_clip", "qfort_no_fallback", "qfort_euclidean")


@dataclass(frozen=True)
class Config:
    loss_cap: float = 2.0
    prior_groups: float = 10.0
    temperature: float = 3.0
    uniform_mix: float = 0.25
    cap_multiplier: float = 2.0
    radius_floor: float = 0.05
    radius_ceiling: float = 2.0
    radius_multiplier: float = 2.0


def wrap(a):
    """Canonical angle in [-pi, pi), including the antipodal tie rule."""
    return (np.asarray(a, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def evidence(improvements, labels, classes, config=Config()):
    """One bounded loss improvement per distinct reference group.

    Shrink class effects towards zero. Normal-approximation bounds are
    descriptive scores, not coverage or simultaneous confidence guarantees.
    A class with fewer than three groups is explicitly unknown.
    """
    x = np.asarray(improvements, dtype=np.float64)
    y = np.asarray(labels)
    if x.ndim != 1 or y.shape != x.shape or classes < 1:
        raise ValueError("Invalid evidence shape")
    if not np.isfinite(x).all() or not np.isin(y, np.arange(classes)).all():
        raise ValueError("Invalid evidence values")
    x = np.clip(x, -config.loss_cap, config.loss_cap)
    rows = []
    for c in range(classes):
        a = x[y == c]
        n = len(a)
        if n < 3:
            rows.append(dict(c=c, n=n, mean=None, lo=None, hi=None))
            continue
        shrink = n / (n + config.prior_groups)
        m = float(a.mean()) * shrink
        # Shrink utility but retain an uncertainty penalty for small support.
        width = 1.96 * float(a.std(ddof=1)) / np.sqrt(n)
        rows.append(dict(c=c, n=n, mean=m, lo=m-width, hi=m+width))
    observed = [r for r in rows if r["mean"] is not None]
    mean = float(np.mean([r["mean"] for r in observed])) if observed else 0.0
    upper = float(np.mean([r["hi"] for r in observed])) if observed else None
    specialist = max([0.0] + [r["lo"] for r in observed])
    return dict(coverage=len(observed)/classes, mean=mean, upper=upper,
                specialist=float(specialist), class_evidence=rows)


def capped_probability(p, cap):
    """Proportional water filling, with guaranteed feasibility for p > 0."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Expected positive finite probability inputs")
    if not 1/len(p) <= cap <= 1:
        raise ValueError("Infeasible cap")
    out = np.zeros_like(p)
    indices = np.arange(len(p))
    remaining = 1.0
    while len(indices):
        weights = remaining * p[indices] / p[indices].sum()
        over = weights > cap
        if not over.any():
            out[indices] = weights
            break
        out[indices[over]] = cap
        indices = indices[~over]
        remaining = 1 - out.sum()
    if not np.isclose(out.sum(), 1) or (out > cap+1e-12).any():
        raise ArithmeticError("Weight projection failure")
    return out


def aggregate(updates, periodic, ev, method="qfort", config=Config()):
    """Aggregate finite client vectors; return tangent step and diagnostics.

    All participants retain a strictly positive floor. Uniform fallback is
    explicit when evidence is wholly unknown or adverse. A zero step may
    still arise from genuinely zero or cancelling updates.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    d = np.asarray(updates, dtype=np.float64).copy()
    mask = np.asarray(periodic, dtype=bool)
    if d.ndim != 2 or not d.shape[0] or mask.shape != (d.shape[1],):
        raise ValueError("Invalid update or periodic mask shape")
    if not np.isfinite(d).all() or len(ev) != len(d):
        raise ValueError("Nonfinite or misaligned updates")
    n = len(d)
    if method != "qfort_euclidean":
        d[:, mask] = wrap(d[:, mask])
    norms = np.linalg.norm(d, axis=1)
    positive = norms[norms > 0]
    median = float(np.median(positive)) if len(positive) else 0.0
    radius = float(np.clip(config.radius_multiplier * median,
                           config.radius_floor, config.radius_ceiling))
    clipped = method != "qfort_no_clip"
    scales = np.minimum(1.0, radius / np.maximum(norms, 1e-30)) if clipped else np.ones(n)
    d *= scales[:, None]
    # Class evidence acts only on observed classes. No missing-class claim.
    use_specialist = method != "qfort_no_specialist"
    scores = np.array([
        e["coverage"] * (e["mean"] -
            (max(0., -e["upper"]) if e["upper"] is not None else 0.) +
            (e["specialist"] if use_specialist else 0.))
        for e in ev
    ])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite trust score")
    unknown = all(e["upper"] is None for e in ev)
    adverse = all(e["upper"] is None or
                  (e["upper"] < 0 and (not use_specialist or e["specialist"] <= 0))
                  for e in ev)
    fallback = method not in {"qfort_uniform", "qfort_no_fallback"} and (unknown or adverse)
    cap = min(1., config.cap_multiplier/n)
    if method == "qfort_uniform" or fallback:
        weights = np.full(n, 1/n)
    else:
        logits = np.clip(config.temperature * scores, -6., 6.)
        p = capped_probability(np.exp(logits - logits.max()), cap)
        weights = (1-config.uniform_mix)*p + config.uniform_mix/n
    step = weights @ d
    actual = weights * np.linalg.norm(d, axis=1)
    if clipped and (actual > cap * radius + 1e-10).any():
        raise ArithmeticError("Direct contribution bound violated")
    return step, dict(weights=weights.tolist(), scores=scores.tolist(),
                      fallback=bool(fallback),
                      fallback_reason=("unknown" if unknown else "adverse") if fallback else None,
                      radius=radius, clipped=clipped,
                      clip_fraction=float(np.mean(scales < 1)),
                      raw_norms=norms.tolist(), clip_scales=scales.tolist(),
                      contribution_norms=actual.tolist(),
                      max_direct_bound=cap*radius if clipped else None,
                      max_weight=float(weights.max()),
                      min_weight=float(weights.min()),
                      effective_clients=float(1/(weights @ weights)),
                      step_norm=float(np.linalg.norm(step)),
                      zero_step=bool(np.linalg.norm(step) <= 1e-12))

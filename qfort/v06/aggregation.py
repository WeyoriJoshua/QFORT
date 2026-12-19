"""Matched v0.5 methods plus reference-free robust and periodic controls."""
import numpy as np

from qfort.v05.aggregation import METHODS as LEGACY, aggregate as legacy_aggregate
from qfort.v03.aggregation import Config, capped_probability, wrap

METHODS = LEGACY + ("trimmed_40", "geomedian", "circular_fedavg", "qfort_anchor")
TRIM_FRACTION = .4
GEOMEDIAN_STEPS = 100
GEOMEDIAN_EPS = 1e-8


def geometric_median(d):
    """Uniform-client smoothed Weiszfeld; no claimed secure aggregation."""
    x = np.asarray(d, dtype=float)
    center = x.mean(axis=0)
    for _ in range(GEOMEDIAN_STEPS):
        dist = np.linalg.norm(x - center, axis=1)
        w = 1 / np.maximum(dist, GEOMEDIAN_EPS)
        w /= w.sum()
        nxt = w @ x
        if np.linalg.norm(nxt - center) <= GEOMEDIAN_EPS * (1 + np.linalg.norm(center)):
            return nxt, w
        center = nxt
    return center, w


def aggregate(updates, periodic, counts, ev, method="qfort_adaptive", config=Config()):
    if method in LEGACY:
        return legacy_aggregate(updates, periodic, counts, ev, method, config)
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    d = np.asarray(updates, dtype=float).copy()
    p = np.asarray(periodic, dtype=bool)
    counts = np.asarray(counts, dtype=float)
    # Reuse the historical input validation and diagnostic radius.
    _, log = legacy_aggregate(d, p, counts, ev, "median", config)
    n = len(d)
    weights = None
    if method == "trimmed_40":
        trim = int(np.floor(TRIM_FRACTION * n))
        if 2 * trim >= n:
            raise ValueError("Trim leaves no client")
        step = np.sort(d, axis=0)[trim:n-trim].mean(axis=0)
    elif method == "geomedian":
        step, weights = geometric_median(d)
    elif method == "circular_fedavg":
        # Circular average of client angular offsets, relative to the server.
        # At a zero resultant the angle is undefined; use zero displacement.
        w = counts / counts.sum()
        step = w @ d
        sin, cos = w @ np.sin(d[:, p]), w @ np.cos(d[:, p])
        step[p] = np.where(np.hypot(sin, cos) > 1e-12, np.arctan2(sin, cos), 0.)
        # Entire update is nonlinear, so direct weights/contribution proxy
        # is intentionally undefined rather than falsely reporting a mixture.
    else:
        d[:, p] = wrap(d[:, p])
        norms = np.linalg.norm(d, axis=1)
        radius = float(np.clip(config.radius_multiplier * np.median(norms),
                               config.radius_floor, config.radius_ceiling))
        cap = min(1., config.cap_multiplier / n)
        weights = capped_probability(counts, cap)
        scales = np.minimum(1., radius / np.maximum(norms, 1e-30))
        step = weights @ (d * scales[:, None])
        log.update(radius=radius, raw_norms=norms.tolist(),
                   clip_scales=scales.tolist(), max_direct_bound=cap*radius,
                   anchor_weights=weights.tolist())
        if (np.max(weights * norms * scales) > cap * radius + 1e-10
                or np.linalg.norm(step) > radius + 1e-10):
            raise ArithmeticError("Anchor bound violation")
    if weights is not None:
        terms = weights * np.asarray(log["raw_norms"]) * np.asarray(log["clip_scales"])
        log.update(weights=weights.tolist(), contribution_norms=terms.tolist(),
                   max_weight=float(weights.max()), effective_clients=float(1/(weights @ weights)))
    log.update(step_norm=float(np.linalg.norm(step)),
               zero_step=bool(np.linalg.norm(step) <= 1e-12))
    return step, log

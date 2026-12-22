"""Controlled row-level interventions; caller must supply disjoint role pools.
Group-atomic allocation is not implemented here: use unique group representatives
or qualify group disjointness separately before any real training.
"""
import numpy as np


def _labels(y):
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or y.dtype.kind not in "iu":
        raise ValueError("Nonempty integer labels required")
    return y


def specialist_partition(y, target, share, seed, clients=10, specialist=0):
    """Fixed client sizes and fixed global class counts; target allocation only.
    Other-class composition is randomized, not held exactly fixed.
    Infeasible requests fail rather than silently changing the requested share.
    """
    y = _labels(y)
    if clients < 2 or not 0 <= specialist < clients or not np.isfinite(share) or not 1/clients <= share <= 1:
        raise ValueError("Invalid design")
    rng = np.random.default_rng(seed)
    target_ids = rng.permutation(np.flatnonzero(y == target))
    other_ids = rng.permutation(np.flatnonzero(y != target))
    n = len(target_ids)
    if not n:
        raise ValueError("Target absent")
    sizes = np.full(clients, len(y)//clients, dtype=int)
    sizes[:len(y)%clients] += 1
    counts = np.zeros(clients, dtype=int)
    counts[specialist] = int(np.floor(n*share+.5))
    others = [i for i in range(clients) if i != specialist]
    q,r = divmod(n-counts[specialist], clients-1)
    counts[others] = q
    counts[others[:r]] += 1
    if (sizes == 0).any() or (counts > sizes).any():
        raise ValueError("Infeasible fixed-size allocation")
    pools = []
    a=b=0
    for size,count in zip(sizes,counts):
        rest = size-count
        pools.append(rng.permutation(np.concatenate((target_ids[a:a+count],other_ids[b:b+rest]))))
        a += count
        b += rest
    return pools, counts


def reference_subset(y, target, budget, full_target, coverage, seed):
    """Nested target prefixes and replacement non-target prefixes, fixed budget.
    Indices are relative to an exclusively reserved reference candidate pool.
    """
    y = _labels(y)
    if not isinstance(budget,(int,np.integer)) or not isinstance(full_target,(int,np.integer)) or not 0 < full_target <= budget or not np.isfinite(coverage) or not 0 <= coverage <= 1:
        raise ValueError("Invalid reference design")
    rng = np.random.default_rng(seed)
    a = rng.permutation(np.flatnonzero(y == target))
    b = rng.permutation(np.flatnonzero(y != target))
    if len(a) < full_target or len(b) < budget:
        raise ValueError("Candidate pool cannot support all coverage levels")
    n = int(np.floor(full_target*coverage+.5))
    return np.sort(np.concatenate((a[:n], b[:budget-n])))


def fault_clients(clients, count, specialist, seed):
    if not 0 <= specialist < clients or not 0 <= count < clients:
        raise ValueError("Invalid fault design")
    return np.sort(np.random.default_rng(seed).choice([i for i in range(clients) if i != specialist], count, replace=False))

"""Reference aggregators and representation diagnostics."""
import math
import torch


def wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def aggregate(states, base, weights, method):
    if method not in {"fedavg", "median", "circular", "reference"}:
        raise ValueError(method)
    w = torch.as_tensor(weights, dtype=torch.float64)
    if not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid weights")
    w = w / w.sum()
    out = {}
    for key in base:
        x = torch.stack([s[key] for s in states]).double()
        shape = (len(w),) + (1,) * (x.ndim - 1)
        ww = w.reshape(shape)
        if method == "median":
            value = x.median(dim=0).values
        elif method == "circular" and key == "theta":
            delta = wrap(x - base[key].double())
            s, c = (ww*delta.sin()).sum(0), (ww*delta.cos()).sum(0)
            direction = torch.atan2(s,c)
            value = wrap(base[key].double() + torch.where(torch.hypot(s,c)>1e-6,
                                                          direction, torch.zeros_like(direction)))
        else:
            value = (ww*x).sum(0)
        out[key] = value.to(base[key].dtype)
    return out


def reference_weights(utilities, counts):
    # Development comparator, NOT the proposed EASA algorithm.
    u = torch.as_tensor(utilities, dtype=torch.float64)
    return (torch.softmax(u, dim=0) * torch.as_tensor(counts)).tolist()


def representation_pair(states):
    """Equivalent representation of first periodic client; diagnostic only."""
    copies = [{k:v.clone() for k,v in state.items()} for state in states]
    if "theta" in copies[0]:
        copies[0]["theta"].view(-1)[0] += 2*math.pi
    return copies

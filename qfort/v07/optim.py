"""Shared vanilla SGD; reference-free comparator updates are explicit."""
import numpy as np
import torch
from torch import nn

from qfort.run import snapshot
from qfort.v03.aggregation import Config
from qfort.v03.runner import flatten, rebuild
from qfort.v06.aggregation import aggregate
from qfort.v06.runner import reference_scores
from qfort.v04.runner import perturb
from .protocol import PROX_MU


def control_update(ci, c, delta, steps, lr):
    """SCAFFOLD option II, including the transmitted model displacement."""
    if steps < 1 or lr <= 0:
        raise ValueError("Invalid local step budget")
    return ci-c-delta/(steps*lr)


def fit_sgd(model, x, y, ids, seed, lr, epochs=1, mu=0., weights=None,
            correction=None):
    """Exact SGD, without momentum, gradient clipping, or Adam interaction."""
    ids = torch.as_tensor(ids, dtype=torch.long)
    if not len(ids):
        raise ValueError("Empty local training partition")
    params = list(model.parameters())
    anchor = [p.detach().clone() for p in params] if mu else []
    if correction is not None:
        parts = []
        offset = 0
        for p in params:
            parts.append(torch.as_tensor(correction[offset:offset+p.numel()],
                                         dtype=p.dtype).reshape(p.shape))
            offset += p.numel()
        if offset != len(correction):
            raise ValueError("Control size mismatch")
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.SGD(params, lr=lr)
    steps = 0
    for _ in range(epochs):
        model.train()
        for b in ids[torch.randperm(len(ids), generator=gen)].split(128):
            optimizer.zero_grad()
            # Mean of weighted losses (not normalize each batch by its weights).
            loss = nn.functional.cross_entropy(model(x[b]), y[b], reduction="none")
            if weights is not None:
                loss = loss*weights[y[b]]
            loss = loss.mean()
            if mu:
                loss = loss + mu/2*sum((p-a).square().sum() for p,a in zip(params,anchor))
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite SGD objective")
            loss.backward()
            if correction is not None:
                for p, part in zip(params,parts):
                    p.grad.add_(part)
            optimizer.step()
            steps += 1
    if not all(torch.isfinite(p).all() for p in params):
        raise ArithmeticError("Nonfinite trained parameters")
    return snapshot(model), steps


def inverse_global_weights(y, classes):
    counts = torch.bincount(y, minlength=classes).float()
    if (counts <= 0).any():
        raise ValueError("Missing global class")
    # Balanced empirical objective. Priors use sampled training rows ONLY.
    return len(y)/(classes*counts)


class FederatedOptimizer:
    def __init__(self, model, method, clients, counts, y, classes):
        self.method = method
        self.cfg = Config()
        self.counts = np.asarray(counts, dtype=float)
        self.classes = classes
        self.base = snapshot(model)
        d, _ = flatten([self.base], self.base)
        self.c = np.zeros(d.shape[1], dtype=np.float64)
        self.ci = np.zeros((clients,d.shape[1]), dtype=np.float64)
        self.weights = inverse_global_weights(y, classes) if method == "class_balanced" else None
        self.payload = sum(t.numel()*t.element_size() for t in self.base.values())

    def round(self, model, x, y, pools, xr, yr, faults, fault, seed, rnd, lr):
        method = self.method
        states, steps = [], []
        for i, ids in enumerate(pools):
            model.load_state_dict(self.base)
            state, k = fit_sgd(model,x,y,ids,seed+1009*rnd+i,lr,
                               mu=PROX_MU if method=="fedprox" else 0.,
                               weights=self.weights,
                               correction=self.c-self.ci[i] if method=="scaffold" else None)
            if i in faults:
                state = perturb(state,self.base,seed,rnd,i,fault)
            states.append(state); steps.append(k)
        d, mask = flatten(states, self.base)
        counts = self.counts
        if method == "scaffold":
            # Full participation, uniform clients, server step size one.
            # In fault cells the control message is reconstructed coherently
            # from the submitted (possibly corrupted) model displacement.
            next_ci = np.stack([control_update(self.ci[i],self.c,d[i],steps[i],lr)
                                for i in range(len(pools))])
            self.c = self.c + (next_ci-self.ci).mean(0)
            self.ci = next_ci
            if not np.allclose(self.c,self.ci.mean(0),atol=1e-9,rtol=1e-9):
                raise ArithmeticError("SCAFFOLD global/control identity")
        mapped = "fedavg" if method in {"fedavg_uniform","fedprox","scaffold","class_balanced"} else method
        if method in {"fedavg_uniform","scaffold"}:
            counts = np.ones_like(counts)
        ev = reference_scores(model,states,self.base,xr,yr,self.classes,mapped,self.cfg)
        step, log = aggregate(d,mask,counts,ev,mapped,self.cfg)
        self.base = rebuild(self.base,step,mapped.startswith("qfort") or mapped=="circular_fedavg")
        model.load_state_dict(self.base)
        log["local_steps"] = sum(steps)
        # Include float64 control vectors in both directions for SCAFFOLD.
        log["model_control_bytes"] = int(2*len(pools)*(self.payload+
            (self.c.nbytes if method=="scaffold" else 0)))
        # Per-campaign once-off class histogram reports and class weight broadcasts.
        if method=="class_balanced" and rnd==0:
            log["model_control_bytes"] += len(pools)*self.classes*(8+4)
        return log

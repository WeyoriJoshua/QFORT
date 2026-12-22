"""Predictive evaluation of fixed-mixture specialist removal."""
import numpy as np
from .diagnostics import specialist_removal


def target_loss(logits, labels, target):
    z = np.asarray(logits,dtype=float)
    y = np.asarray(labels)
    if z.ndim != 2 or not z.shape[1] or y.shape != (len(z),) or y.dtype.kind not in "iu" or not np.isfinite(z).all():
        raise ValueError("Invalid logits or labels")
    if (y < 0).any() or (y >= z.shape[1]).any() or not 0 <= target < z.shape[1]:
        raise ValueError("Invalid class")
    a = z[y == target]
    if not len(a):
        raise ValueError("Target class absent from evaluation")
    a = a-a.max(axis=1,keepdims=True)
    loss = np.log(np.exp(a).sum(axis=1))-a[:,target]
    if not np.isfinite(loss).all():
        raise ArithmeticError("Nonfinite loss")
    return float(loss.mean())


def removal_effect(updates, weights, specialist, predict_step, labels, target):
    """predict_step must evaluate base + supplied step on the same held-out rows.
    No reweighting by the defense, retraining, or test-based selection.
    """
    full, removed = specialist_removal(updates,weights,specialist)
    a = target_loss(predict_step(full),labels,target)
    b = target_loss(predict_step(removed),labels,target)
    return {"full_target_loss":a,"removed_target_loss":b,"loss_increase":b-a}

"""FedLC logit margin with explicit observed-class restriction."""
import torch
import torch.nn.functional as F

def calibrated_loss(logits, labels, counts, tau=1.0):
    counts=torch.as_tensor(counts,device=logits.device,dtype=logits.dtype)
    if logits.ndim!=2 or counts.shape!=(logits.shape[1],) or not torch.isfinite(counts).all() or (counts<0).any() or tau<0:
        raise ValueError("Invalid counts, logits or margin")
    if not (counts>0).all():
        raise ValueError("Original finite-count margin requires positive counts; absent-class policy not qualified")
    return F.cross_entropy(logits-tau*counts.pow(-0.25),labels)

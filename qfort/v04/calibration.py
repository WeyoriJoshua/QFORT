"""Validation/calibration-only binary alert threshold and weighted metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TARGETS=(.01,.05)


def attack_margin(logits, benign):
    z=np.asarray(logits,dtype=np.float64)
    if z.ndim!=2 or z.shape[1]<2 or not 0<=benign<z.shape[1] or not np.isfinite(z).all():
        raise ValueError("Invalid logits")
    mask=np.arange(z.shape[1])!=benign
    attacks=z[:,mask]; top=attacks.max(1)
    # log(sum(exp(attack logits))) - benign logit.
    return top+np.log(np.exp(attacks-top[:,None]).sum(1))-z[:,benign]


def choose_threshold(logits,y,weights,benign,target):
    """Largest feasible alert set from calibration benign scores only.

    Strict score > threshold handles tied scores conservatively. This is an
    empirical weighted FPR target, not a population risk guarantee.
    """
    if not 0<target<1:
        raise ValueError("Invalid FPR target")
    score=attack_margin(logits,benign)
    y=np.asarray(y);w=np.asarray(weights,dtype=float)
    if y.shape!=score.shape or w.shape!=score.shape or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("Invalid calibration weights")
    benign_mask=y==benign
    if not benign_mask.any():
        raise ValueError("No benign calibration groups")
    values=score[benign_mask]; mass=w[benign_mask]
    order=np.argsort(values,kind="stable")
    values=values[order];mass=mass[order]
    cutoff=(1-target)*mass.sum()
    i=min(len(values)-1,int(np.searchsorted(np.cumsum(mass),cutoff,side="left")))
    threshold=float(values[i])
    attained=float(mass[values>threshold].sum()/mass.sum())
    # Avoid floating-roundoff violation by moving to the next observed score.
    if attained>target+1e-12:
        threshold=float(values[min(i+1,len(values)-1)])
        attained=float(mass[values>threshold].sum()/mass.sum())
    if attained>target+1e-12:
        raise ArithmeticError("Calibration cap failed")
    return dict(threshold=threshold,target_fpr=float(target),calibration_fpr=attained,
                benign_groups=int(benign_mask.sum()),benign_weight=float(mass.sum()))


def classify(logits,benign,threshold=None):
    z=np.asarray(logits,dtype=np.float64)
    if threshold is None:
        return z.argmax(1)
    a=z.copy();a[:,benign]=-np.inf
    return np.where(attack_margin(z,benign)>threshold,a.argmax(1),benign)


def evaluate(logits,y,weights,benign,rare,threshold=None,ranks=False):
    z=np.asarray(logits,dtype=np.float64);y=np.asarray(y,dtype=int)
    w=np.asarray(weights,dtype=np.float64);k=z.shape[1]
    if y.shape!=(len(z),) or w.shape!=y.shape or not np.isfinite(w).all() or (w<=0).any() or not np.isin(y,np.arange(k)).all():
        raise ValueError("Invalid evaluation labels/weights")
    pred=classify(z,benign,threshold)
    a=np.bincount(y*k+pred,weights=w,minlength=k*k).reshape(k,k)
    support,predicted=a.sum(1),a.sum(0);tp=np.diag(a)
    recall=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros_like(tp),where=support+predicted>0)
    n=support.sum()
    denom=np.sqrt(max(0,(n*n-predicted@predicted)*(n*n-support@support)))
    attack=np.arange(k)!=benign
    fp=a[benign,attack].sum(); detected=a[np.ix_(attack,attack)].sum()
    positives=fp+detected
    result=dict(macro_f1=float(f1.mean()),mcc=float((n*tp.sum()-support@predicted)/denom if denom else 0.),
        balanced_accuracy=float(recall.mean()),rare_recall=float(recall[rare].mean()),
        fpr=float(fp/support[benign]),tpr=float(detected/support[attack].sum()),
        precision=float(detected/positives if positives else 0.),alerts=float(positives),
        false_alerts=float(fp),estimated_rows=float(n),per_class_recall=recall.tolist(),
        class_support=support.tolist(),confusion=a.tolist())
    if ranks:
        score=attack_margin(z,benign); binary=y!=benign
        result.update(roc_auc=float(roc_auc_score(binary,score,sample_weight=w)),
                      average_precision=float(average_precision_score(binary,score,sample_weight=w)))
    return result

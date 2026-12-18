"""Recomputable operating points and finite-population sample diagnostics."""
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from qfort.v04.calibration import attack_margin,TARGETS


def scores(logits,benign):
    z=np.asarray(logits,dtype=np.float64);s=attack_margin(z,benign)
    attacks=z.copy();attacks[:,benign]=-np.inf
    return s,z.argmax(1).astype(np.int16),attacks.argmax(1).astype(np.int16)


def threshold(score,y,w,benign,target):
    score=np.asarray(score,dtype=float);y=np.asarray(y);w=np.asarray(w,dtype=float)
    if (not 0<target<1 or score.ndim!=1 or y.shape!=score.shape or w.shape!=score.shape or
        not np.isfinite(score).all() or not np.isfinite(w).all() or (w<=0).any()):
        raise ValueError("Invalid threshold inputs")
    mask=y==benign
    if not mask.any():
        raise ValueError("No benign calibration data")
    a=score[mask];mass=w[mask];order=np.argsort(a,kind="stable")
    a=a[order];mass=mass[order]
    i=min(len(a)-1,int(np.searchsorted(np.cumsum(mass),(1-target)*mass.sum(),side="left")))
    t=float(a[i]);attained=float(mass[a>t].sum()/mass.sum())
    if attained>target+1e-12:
        t=float(a[min(i+1,len(a)-1)]);attained=float(mass[a>t].sum()/mass.sum())
    if attained>target+1e-12:
        raise ArithmeticError("Empirical calibration target not met")
    return dict(target_fpr=float(target),threshold=t,calibration_fpr=attained,
                benign_groups=int(mask.sum()),benign_weight=float(mass.sum()))


def evaluate(pred,y,w,classes,benign,rare,score=None):
    """Weighted confusion; unsupported classes explicitly marked in subgroups."""
    pred=np.asarray(pred,dtype=int);y=np.asarray(y,dtype=int);w=np.asarray(w,dtype=float)
    if (pred.shape!=y.shape or y.shape!=w.shape or y.ndim!=1 or not len(y) or
        not np.isfinite(w).all() or (w<=0).any() or
        not np.isin(y,np.arange(classes)).all() or not np.isin(pred,np.arange(classes)).all()):
        raise ValueError("Invalid predictions")
    m=np.bincount(y*classes+pred,weights=w,minlength=classes*classes).reshape(classes,classes)
    s=m.sum(1);p=m.sum(0);tp=np.diag(m);n=float(s.sum())
    recall=np.divide(tp,s,out=np.zeros_like(s),where=s>0)
    f1=np.divide(2*tp,s+p,out=np.zeros_like(s),where=(s+p)>0)
    supp=s>0;rare=np.asarray(rare,dtype=int);rare=rare[supp[rare]]
    denom=np.sqrt(max(0.,(n*n-p@p)*(n*n-s@s)))
    attack=np.arange(classes)!=benign;fp=float(m[benign,attack].sum())
    detected=float(m[np.ix_(attack,attack)].sum());positives=fp+detected
    out=dict(macro_f1=float(f1[supp].mean()),mcc=float((n*tp.sum()-s@p)/denom if denom else 0.),
             balanced_accuracy=float(recall[supp].mean()),rare_recall=float(recall[rare].mean()) if len(rare) else None,
             fpr=fp/float(s[benign]) if s[benign]>0 else None,
             tpr=detected/float(s[attack].sum()) if s[attack].sum()>0 else None,
             precision=detected/positives if positives else 0.,accuracy=float(tp.sum()/n),
             alerts=positives,false_alerts=fp,estimated_rows=n,per_class_recall=recall.tolist(),
             supported_classes=np.flatnonzero(supp).tolist(),class_support=s.tolist(),confusion=m.tolist())
    if score is not None:
        binary=y!=benign
        if binary.any() and (~binary).any():
            out.update(roc_auc=float(roc_auc_score(binary,score,sample_weight=w)),
                       average_precision=float(average_precision_score(binary,score,sample_weight=w)))
    return out


def ratio_se(event,y,w,multiplicity,pi,classes,benign):
    """Linearized design SE conditional on frozen scores/threshold.

    Independent simple random samples without replacement of remaining
    group/class pairs, after certainty pairs. No sampling variance for census
    classes. Does not include model, calibration-threshold, or domain-shift
    uncertainty. Returns None if a sampled stratum has insufficient support.
    """
    event=np.asarray(event,dtype=float);y=np.asarray(y);w=np.asarray(w,dtype=float)
    count=np.asarray(multiplicity,dtype=float);pi=np.asarray(pi,dtype=float)
    se=[];mass=[]
    for c in range(classes):
        mask=y==c;total=w[mask].sum();mass.append(float(total))
        if total<=0:
            se.append(None);continue
        rate=float(w[mask]@event[mask]/total)
        sample=mask & (pi<1)
        n=int(sample.sum())
        if not n:
            se.append(0.);continue
        if n<2 or not np.allclose(pi[sample],pi[sample][0]):
            se.append(None);continue
        N=n/pi[sample][0]
        residual=count[sample]*(event[sample]-rate)
        var=N*N*(1-n/N)*float(residual.var(ddof=1))/n
        ht=float((count[mask]/pi[mask]).sum())
        se.append(float(np.sqrt(max(0.,var))/ht))
    a=[c for c in range(classes) if c!=benign];tot=sum(mass[c] for c in a)
    tpr=None if not tot or any(se[c] is None for c in a) else float(np.sqrt(sum((mass[c]/tot*se[c])**2 for c in a)))
    return dict(fpr_design_se=se[benign],tpr_design_se=tpr,per_class_alert_design_se=se)


def evaluate_views(pred,y,w,group_w,ambiguous,classes,benign,rare,score=None):
    out=dict(flow=evaluate(pred,y,w,classes,benign,rare,score),
             group_balanced=evaluate(pred,y,group_w,classes,benign,rare))
    for name,mask in (("ambiguous",ambiguous),("consistent",~ambiguous)):
        out[name]=evaluate(pred[mask],y[mask],w[mask],classes,benign,rare) if mask.any() else None
    return out

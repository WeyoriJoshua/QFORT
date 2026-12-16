"""Comparators and provisional evidence-aware selective aggregation."""
import math
import numpy as np
import torch
from qfort.aggregate import wrap


def delta(state,base,geometry):
    return {k:wrap(v-base[k]) if geometry and k=="theta" else v-base[k] for k,v in state.items()}


def cap_weights(weights,cap):
    """Project positive weights by proportional water filling; zero stays zero."""
    w=np.asarray(weights,dtype=float)
    if (w<0).any() or not np.isfinite(w).all() or (w>0).sum()*cap<1-1e-10:
        return None
    result=np.zeros_like(w)
    active=w>0
    remainder=1.
    while active.any():
        provisional=remainder*w[active]/w[active].sum()
        idx=np.flatnonzero(active)
        over=provisional>cap
        if not over.any():
            result[idx]=provisional
            break
        result[idx[over]]=cap
        remainder=1-result.sum()
        active[idx[over]]=False
        if remainder<1e-12:
            break
    return result


def evidence(improvements,labels,classes):
    """Class-macro utility and descriptive normal-approximation uncertainty.
    Group-correlated observations invalidate naive row-level intervals; caller
    supplies one observation per reference feature group. Not risk guarantees."""
    improvements=np.asarray(improvements,dtype=float)
    labels=np.asarray(labels)
    if improvements.ndim!=1 or labels.ndim!=1 or improvements.shape!=labels.shape:
        raise ValueError("Evidence inputs must be aligned one-dimensional arrays")
    if classes<1 or not np.isfinite(improvements).all() or not np.isin(labels,np.arange(classes)).all():
        raise ValueError("Invalid evidence values or class labels")
    u=[]
    for c in range(classes):
        a=improvements[labels==c]
        if len(a)<3:
            continue
        mean=float(a.mean())
        se=float(a.std(ddof=1)/math.sqrt(len(a)))
        u.append(dict(c=c,n=len(a),mean=mean,lo=mean-1.96*se,hi=mean+1.96*se,se=se))
    if not u:
        return dict(mean=0.,lo=None,hi=None,coverage=0.,class_evidence=[])
    m=float(np.mean([x["mean"] for x in u]))
    # Conservative sum of classwise SEs; descriptive only, not simultaneous CI.
    width=1.96*float(np.mean([x["se"] for x in u]))
    return dict(mean=m,lo=m-width,hi=m+width,coverage=len(u)/classes,class_evidence=u)


def select(states,base,counts,ev,method):
    n=len(states)
    geometry=method in {"circular","easa"}
    ds=[delta(s,base,geometry) for s in states]
    w=np.asarray(counts,dtype=float)
    decisions=["unscored"]*n
    step=1.
    if method=="reference":
        utility=np.array([e["mean"] for e in ev])
        w=w*np.exp(np.clip(5*utility,-10,10))
    elif method in {"easa","easa_euclidean"}:
        factors=[]
        decisions=[]
        for e in ev:
            if e["hi"] is not None and e["hi"]<-.005:
                factors.append(0.);decisions.append("reject")
            elif e["coverage"]==1 and e["lo"] is not None and e["lo"]>.005:
                factors.append(1.);decisions.append("accept")
            else:
                factors.append(.35);decisions.append("defer")
        w=cap_weights(np.sqrt(w)*np.array(factors),min(1.,2/n))
        if w is None:
            return {k:v.clone() for k,v in base.items()},np.zeros(n),decisions,True
        # Attenuate the absolute global step as well as relative client weights.
        # If every client is deferred, the global step is 0.35, not 1.
        step=float(np.dot(w,np.array(factors)))
        # Bound individual update norms using geometry-consistent deltas.
        norms=np.array([math.sqrt(sum(float(v.square().sum()) for v in d.values())) for d in ds])
        limit=max(1e-8,2*float(np.median(norms)))
        ds=[{k:v*min(1.,limit/max(norm,1e-12)) for k,v in d.items()} for d,norm in zip(ds,norms)]
    w=w/w.sum()
    out={}
    for key in base:
        a=torch.stack([d[key] for d in ds]).double()
        weight=torch.as_tensor(w,dtype=a.dtype,device=a.device).reshape((n,)+(1,)*(a.ndim-1))
        if method=="median":
            change=a.median(0).values
        elif method=="trimmed":
            trim=max(1,int(.2*n))
            if 2*trim>=n:
                raise ValueError("Too few clients for trimmed mean")
            change=a.sort(0).values[trim:n-trim].mean(0)
        elif geometry and key=="theta":
            s,c=(weight*a.sin()).sum(0),(weight*a.cos()).sum(0)
            change=torch.where(torch.hypot(s,c)>1e-6,torch.atan2(s,c),torch.zeros_like(s))
        else:
            change=(weight*a).sum(0)
        value=base[key]+step*change.to(base[key].dtype)
        out[key]=wrap(value) if geometry and key=="theta" else value
    # Median/trimmed mean have no scalar contribution weights; return NaN-free None.
    return out,(None if method in {"median","trimmed"} else w*step),decisions,False

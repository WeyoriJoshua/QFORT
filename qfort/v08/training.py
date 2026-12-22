"""Matched MLP cell engine. No data loading or campaign launch here."""
import numpy as np
import torch
from qfort.run import snapshot
from qfort.v03.runner import flatten,rebuild
from qfort.v03.aggregation import Config
from qfort.v06.aggregation import aggregate
from qfort.v06.runner import reference_scores
from qfort.v07.optim import fit_sgd
from qfort.v07.runner import model_instance
from qfort.v02.runner import predict
from .reference_aggregation import fltrust_step
from .preservation import removal_effect,target_loss

METHODS=("fedavg","fltrust_style","qfort_adaptive","median","geomedian")

def train_cell(x,y,pools,xr,yr,xe,ye,target,classes,faults,method,seed,lr=.03,rounds=25):
    """Fixed final round; xe is diagnostic validation, never used for selection."""
    if method not in METHODS or 0 in faults or rounds<1 or lr<=0:
        raise ValueError("Invalid cell")
    model=model_instance(x,classes,"mlp",seed)
    base=snapshot(model)
    counts=np.array([len(p) for p in pools],dtype=float)
    trace=[]
    for rnd in range(rounds):
        states=[]
        for i,ids in enumerate(pools):
            model.load_state_dict(base)
            state,_=fit_sgd(model,x,y,ids,seed+1009*rnd+i,lr)
            if i in faults:
                state={k:2*base[k]-v for k,v in state.items()}
            states.append(state)
        u,mask=flatten(states,base)
        if mask.any():
            raise ValueError("MLP-only engine")
        effective=u
        if method=="fltrust_style":
            model.load_state_dict(base)
            ref,_=fit_sgd(model,xr,yr,np.arange(len(yr)),seed+1009*rnd+100,lr)
            r=flatten([ref],base)[0][0]
            step,w=fltrust_step(u,r)
            norms=np.linalg.norm(u,axis=1)
            effective=np.divide(u,norms[:,None],out=np.zeros_like(u),where=norms[:,None]>0)*np.linalg.norm(r)
            log={"weights":w.tolist(),"reference_norm":float(np.linalg.norm(r))}
        else:
            ev=reference_scores(model,states,base,xr,yr,classes,method,Config())
            step,log=aggregate(u,mask,counts,ev,method,Config())
            w=log.get("weights")
            if w is not None:
                w=np.asarray(w)
                effective=u*np.asarray(log["clip_scales"])[:,None]
        effect=None
        if w is not None and np.sum(w)>0:
            w=np.asarray(w)
            if not np.allclose(w@effective,step,rtol=1e-9,atol=1e-10):
                raise ArithmeticError("Effective mixture mismatch")
            if w[1:].sum()>0:
                def evaluate(d):
                    model.load_state_dict(rebuild(base,d,False))
                    return predict(model,xe).numpy()
                effect=removal_effect(effective,w,0,evaluate,ye.numpy(),target)
            log["effective_contribution_norms"]=(w*np.linalg.norm(effective,axis=1)).tolist()
            log["specialist_weight"]=float(w[0])
        base=rebuild(base,step,False)
        model.load_state_dict(base)
        trace.append({"round":rnd+1,"aggregation":log,"removal":effect})
    return model,trace

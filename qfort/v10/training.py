import numpy as np
import torch
import torch.nn.functional as F
from qfort.v07.runner import model_instance
from qfort.run import snapshot
from qfort.v03.runner import flatten,rebuild
from qfort.v03.aggregation import Config
from qfort.v06.aggregation import aggregate
from qfort.v06.runner import reference_scores
from qfort.v08.reference_aggregation import fltrust_step
from qfort.v09b.training import local_epoch
from .design import allocation

def oracle_epoch(model,x,y,ids,q,seed,lr):
    ids=torch.as_tensor(ids,dtype=torch.long)
    counts=torch.bincount(y[ids],minlength=len(q)).float()
    probs=torch.as_tensor(q,dtype=torch.float64)[y[ids]]/counts[y[ids]]
    g=torch.Generator().manual_seed(seed)
    order=ids[torch.multinomial(probs,len(ids),replacement=True,generator=g)]
    opt=torch.optim.SGD(model.parameters(),lr=lr);model.train()
    for batch in order.split(128):
        opt.zero_grad();F.cross_entropy(model(x[batch]),y[batch]).backward();opt.step()
    return snapshot(model),torch.bincount(y[order],minlength=len(q)).tolist(),len(list(order.split(128)))

def krum(u,f,multi=False):
    n=len(u)
    if n<2*f+3: raise ValueError("Krum assumption violated")
    d=((u[:,None,:]-u[None,:,:])**2).sum(2)
    np.fill_diagonal(d,np.inf)
    scores=np.sort(d,axis=1)[:,:n-f-2].sum(1)
    ids=np.argsort(scores,kind="stable")[:n-f-2 if multi else 1]
    w=np.zeros(n);w[ids]=1/len(ids)
    return w@u,w

def train(data,pools,ref,faults,key,k,target,rounds):
    seed,share,obj,method,nfault,attack,coverage,kind=key
    x,y=data["train"];xr,yr=data["reference"];xr,yr=xr[ref],yr[ref]
    model=model_instance(x,k,kind,seed);base=snapshot(model)
    counts=np.array([len(p) for p in pools]);hist=np.stack([torch.bincount(y[p],minlength=k).numpy() for p in pools])
    q=allocation(hist,target) if obj=="oracle_sampling" else None
    trace=[]
    for r in range(rounds):
        states=[];exposure=np.zeros(k,dtype=int);steps=0
        for i,p in enumerate(pools):
            model.load_state_dict(base)
            args=(model,x,y,p)
            if q is None: state,e,s=local_epoch(*args,k,obj,seed+1009*r+i,.03)
            else: state,e,s=oracle_epoch(*args,q[i],seed+1009*r+i,.03)
            states.append(state);exposure+=e;steps+=s
        u,mask=flatten(states,base)
        # Reference-aware attack has privileged access to server reference.
        if method=="fltrust_style" or attack=="reference_aligned":
            model.load_state_dict(base)
            rs,_,_=local_epoch(model,xr,yr,np.arange(len(yr)),k,"ce",seed+1009*r+100,.03)
            rv=flatten([rs],base)[0][0]
        for i in faults:
            if attack=="reverse": u[i]=-u[i]
            elif attack=="replacement": u[i]=-10*u[i]
            elif attack=="reference_aligned": u[i]=rv
        states=[rebuild(base,v,False) for v in u]
        w=None
        if method=="fedavg": w=counts/counts.sum();step=w@u
        elif method in ("krum","multikrum"): step,w=krum(u,nfault,method=="multikrum")
        elif method=="fltrust_style": step,w=fltrust_step(u,rv)
        else:
            ev=reference_scores(model,states,base,xr,yr,k,method,Config())
            step,log=aggregate(u,mask,counts,ev,method,Config())
            w=log.get("weights")
        base=rebuild(base,step,False);model.load_state_dict(base)
        trace.append({"round":r+1,"exposure":exposure.tolist(),"steps":steps,"fault_weight":float(np.asarray(w)[faults].sum()) if w is not None else None,"specialist_weight":float(w[0]) if w is not None else None,"step_norm":float(np.linalg.norm(step))})
    return model,trace

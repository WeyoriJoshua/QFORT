import numpy as np
import torch
import torch.nn.functional as F
from qfort.v07.runner import model_instance
from qfort.run import snapshot
from qfort.v03.runner import flatten,rebuild
from qfort.v07.optim import control_update
from qfort.v10.design import allocation

def global_prior_prob(hist):
    hist=np.asarray(hist,dtype=float)
    total=hist.sum(0)
    inv=np.divide(1.,total,out=np.zeros_like(total),where=total>0)
    mass=hist*inv
    return mass/mass.sum(1,keepdims=True)

def train(data,pools,ref,faults,key,k,target,rounds,lr):
    seed,share,obj,method,nfault,attack,coverage,kind=key
    if nfault or kind!="mlp": raise ValueError("Clean MLP protocol")
    x,y=data["train"]
    model=model_instance(x,k,kind,seed);base=snapshot(model)
    sizes=np.array([len(p) for p in pools])
    hist=np.stack([torch.bincount(y[p],minlength=k).numpy() for p in pools])
    q=allocation(hist,target) if obj=="oracle_sampling" else global_prior_prob(hist) if obj=="global_prior" else None
    d=flatten([base],base)[0].shape[1]
    c=np.zeros(d);ci=np.zeros((len(pools),d));trace=[]
    for r in range(rounds):
        states=[];exposure=np.zeros(k,dtype=int);steps=[]
        for i,p in enumerate(pools):
            model.load_state_dict(base);model.train()
            ids=torch.as_tensor(p,dtype=torch.long)
            counts=torch.as_tensor(hist[i],dtype=torch.float32)
            g=torch.Generator().manual_seed(seed+1009*r+i)
            if q is not None:
                probs=torch.as_tensor(q[i],dtype=torch.float64)[y[ids]]/counts[y[ids]]
                order=ids[torch.multinomial(probs,len(ids),replacement=True,generator=g)]
            elif obj=="balanced_sampling":
                order=ids[torch.multinomial(1/counts[y[ids]],len(ids),replacement=True,generator=g)]
            else: order=ids[torch.randperm(len(ids),generator=g)]
            params=list(model.parameters());anchor=[p.detach().clone() for p in params]
            opt=torch.optim.SGD(params,lr=lr)
            for b in order.split(128):
                opt.zero_grad();z=model(x[b])
                if obj=="weighted_ce": loss=F.cross_entropy(z,y[b],weight=counts.clamp_min(1).reciprocal())
                elif obj=="fedlc_style":
                    # Count-floor adaptation of class-dependent logit margins.
                    loss=F.cross_entropy(z-counts.clamp_min(1).pow(-.25),y[b])
                else: loss=F.cross_entropy(z,y[b])
                if method=="fedprox": loss=loss+.05*sum((p-a).square().sum() for p,a in zip(params,anchor))
                if not torch.isfinite(loss): raise ArithmeticError("Nonfinite loss")
                loss.backward()
                if method=="scaffold":
                    offset=0
                    for p in params:
                        n=p.numel()
                        p.grad.add_(torch.as_tensor((c-ci[i])[offset:offset+n],dtype=p.dtype).reshape(p.shape))
                        offset+=n
                    if offset!=d: raise ValueError("Control dimension mismatch")
                opt.step()
            states.append(snapshot(model));steps.append(len(list(order.split(128))))
            exposure+=torch.bincount(y[order],minlength=k).numpy()
        u,mask=flatten(states,base)
        if mask.any() or not np.isfinite(u).all(): raise ArithmeticError("Invalid updates")
        if method=="scaffold":
            ci=np.stack([control_update(ci[i],c,u[i],steps[i],lr) for i in range(len(pools))])
            c=ci.mean(0)
        w=sizes/sizes.sum()
        base=rebuild(base,w@u,False);model.load_state_dict(base)
        trace.append({"round":r+1,"exposure":exposure.tolist(),"steps":sum(steps),"step_norm":float(np.linalg.norm(w@u))})
    return model,trace

"""Synthetic integration only; not a real-data benchmark or faithful FLTrust."""
import json
import numpy as np
from .design import specialist_partition, reference_subset, fault_clients
from .qualification import qualify_roles, qualify_unique_training_groups
from .diagnostics import concentration
from .reference_aggregation import fltrust_step
from .preservation import removal_effect, target_loss


def gradient(w,x,y):
    z=x@w
    z-=z.max(axis=1,keepdims=True)
    p=np.exp(z)
    p/=p.sum(axis=1,keepdims=True)
    p[np.arange(len(y)),y]-=1
    return x.T@p/len(y)


def run(seed=101):
    rng=np.random.default_rng(seed)
    y=np.concatenate([np.tile([0,0,0,0,0,0,0,0,0,1],100),
                      np.tile([0,0,0,1],100),np.tile([0,1],100)])
    x=rng.normal(size=(len(y),4))
    x[:,0]+=y*2
    x=np.column_stack([x,np.ones(len(y))])
    train=np.arange(1000)
    ref=np.arange(1000,1400)
    test=np.arange(1400,1600)
    groups=np.arange(len(y))
    qualify_roles(groups,{"train":train,"reference":ref,"test":test})
    qualify_unique_training_groups(groups,train)
    rows=[]
    for share in [.1,.4,.7,1.]:
        pools,counts=specialist_partition(y[train],1,share,seed)
        for coverage in [0,.25,.5,1.]:
            rid=ref[reference_subset(y[ref],1,100,40,coverage,seed)]
            for count in [0,2]:
                faults=fault_clients(10,count,0,seed)
                for method in ["fedavg","fltrust_style"]:
                    w=np.zeros((x.shape[1],2))
                    for rnd in range(3):
                        u=np.stack([-.1*gradient(w,x[train[p]],y[train[p]]).ravel() for p in pools])
                        u[faults]*=-1
                        if method=="fedavg":
                            weights=np.full(10,.1)
                            effective=u
                            step=weights@u
                        else:
                            r=-.1*gradient(w,x[rid],y[rid]).ravel()
                            step,weights=fltrust_step(u,r)
                            norms=np.linalg.norm(u,axis=1)
                            effective=np.divide(u,norms[:,None],out=np.zeros_like(u),where=norms[:,None]>0)*np.linalg.norm(r)
                        effect=None
                        if weights.sum()>0 and weights[1:].sum()>0:
                            effect=removal_effect(effective,weights,0,lambda d:x[test]@(w+d.reshape(w.shape)),y[test],1)
                        w+=step.reshape(w.shape)
                    rows.append({"share":share,"coverage":coverage,"faults":count,"method":method,"kci":concentration(counts),"target_loss":target_loss(x[test]@w,y[test],1),"removal":effect})
    if len(rows)!=64:
        raise AssertionError("Incomplete smoke matrix")
    return rows


if __name__=="__main__":
    print(json.dumps({"synthetic_only":True,"cells":run()},allow_nan=False))

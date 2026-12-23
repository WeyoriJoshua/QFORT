import numpy as np
import torch
import torch.nn.functional as F
from qfort.v07.runner import model_instance
from qfort.run import snapshot
from qfort.v03.runner import flatten,rebuild

METHODS=("ce","weighted_ce","balanced_sampling","balanced_softmax")

def local_epoch(model,x,y,ids,k,method,seed,lr):
    ids=torch.as_tensor(ids,dtype=torch.long)
    counts=torch.bincount(y[ids],minlength=k).float()
    g=torch.Generator().manual_seed(seed)
    if method=="balanced_sampling":
        order=ids[torch.multinomial(1/counts[y[ids]],len(ids),replacement=True,generator=g)]
    else:
        order=ids[torch.randperm(len(ids),generator=g)]
    opt=torch.optim.SGD(model.parameters(),lr=lr)
    model.train()
    steps=0
    for batch in order.split(128):
        opt.zero_grad()
        z=model(x[batch]); labels=y[batch]
        if method=="weighted_ce":
            w=counts.clamp_min(1).reciprocal()
            loss=F.cross_entropy(z,labels,weight=w)
        elif method=="balanced_softmax":
            # Absent classes retain a one-count floor; do not remove logits.
            loss=F.cross_entropy(z+counts.clamp_min(1).log(),labels)
        else:
            loss=F.cross_entropy(z,labels)
        loss.backward();opt.step();steps+=1
    return snapshot(model),torch.bincount(y[order],minlength=k).tolist(),steps

def train(x,y,pools,k,method,seed,lr,rounds,central=False):
    model=model_instance(x,k,"mlp",seed)
    base=snapshot(model)
    weights=np.array([len(p) for p in pools],dtype=float)
    weights/=weights.sum()
    trace=[]
    for r in range(rounds):
        states=[]; exposure=np.zeros(k,dtype=int);steps=0
        for i,ids in enumerate(pools):
            if not central: model.load_state_dict(base)
            state,e,s=local_epoch(model,x,y,ids,k,method,seed+1009*r+i,lr)
            states.append(state);exposure+=e;steps+=s
        if not central:
            u,mask=flatten(states,base)
            if mask.any(): raise ValueError("MLP only")
            base=rebuild(base,weights@u,False)
            model.load_state_dict(base)
        trace.append({"round":r+1,"exposure":exposure.tolist(),"steps":steps})
    return model,trace

import copy
import numpy as np
import torch
import torch.nn.functional as F
from qfort.v11.training import train as historical_train
from qfort.v07.runner import model_instance
from qfort.run import snapshot
from qfort.v03.runner import flatten,rebuild

def train(data,pools,ref,faults,key,k,target,rounds,lr):
    seed,share,obj,method,nfault,attack,coverage,kind=key
    if nfault or method!="fedavg" or kind!="mlp":
        raise ValueError("Clean module only")
    if obj!="inheritance_control":
        translated=list(key)
        if obj=="fedlc_floor": translated[2]="fedlc_style"
        return historical_train(data,pools,ref,faults,translated,k,target,rounds,lr)
    # Explicit simplified control: balanced resampling plus frozen global
    # teacher logit distillation. Not BalanceFL.
    x,y=data["train"]
    model=model_instance(x,k,kind,seed)
    base=snapshot(model)
    teacher=copy.deepcopy(model)
    sizes=np.array([len(p) for p in pools])
    trace=[]
    for r in range(rounds):
        teacher.load_state_dict(base);teacher.eval()
        states=[];exposure=np.zeros(k,dtype=int);steps=0
        for i,p in enumerate(pools):
            model.load_state_dict(base);model.train()
            ids=torch.as_tensor(p,dtype=torch.long)
            counts=torch.bincount(y[ids],minlength=k)
            gen=torch.Generator().manual_seed(seed+1009*r+i)
            order=ids[torch.multinomial(1./counts[y[ids]],len(ids),replacement=True,generator=gen)]
            opt=torch.optim.SGD(model.parameters(),lr=lr)
            for b in order.split(128):
                opt.zero_grad()
                z=model(x[b])
                with torch.no_grad(): t=teacher(x[b])
                loss=F.cross_entropy(z,y[b])+F.kl_div(F.log_softmax(z/2,dim=1),F.softmax(t/2,dim=1),reduction="batchmean")*4
                if not torch.isfinite(loss): raise ArithmeticError("Nonfinite loss")
                loss.backward();opt.step();steps+=1
            exposure+=torch.bincount(y[order],minlength=k).numpy()
            states.append(snapshot(model))
        u,mask=flatten(states,base)
        if mask.any() or not np.isfinite(u).all(): raise ArithmeticError("Invalid updates")
        step=(sizes/sizes.sum())@u
        base=rebuild(base,step,False);model.load_state_dict(base)
        trace.append({"round":r+1,"exposure":exposure.tolist(),"steps":steps,"step_norm":float(np.linalg.norm(step))})
    return model,trace

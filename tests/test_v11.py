import numpy as np
import torch
from qfort.v11.design import grid
from qfort.v11.training import global_prior_prob,train

def test_grid():
    keys=list(grid([101],"pilot"))
    assert len(keys)==72==len(set(map(tuple,keys)))

def test_global_prior():
    h=np.array([[9,1],[10,0]])
    q=global_prior_prob(h)
    assert np.allclose(q.sum(1),1)
    assert q[1,1]==0 and q[0,1]>q[0,0]

def test_training():
    g=torch.Generator().manual_seed(101)
    x=torch.randn(40,4,generator=g);y=torch.tensor([0,1]*20)
    pools=[np.arange(20),np.arange(20,40)]
    for method in ("fedavg","fedprox","scaffold"):
        for obj in ("ce","oracle_sampling","global_prior","fedlc_style"):
            key=[101,.5,obj,method,0,"clean",0.,"mlp"]
            _,trace=train({"train":(x,y)},pools,[],[],key,2,1,2,.03)
            assert len(trace)==2 and all(sum(t["exposure"])==40 for t in trace)

import torch
import numpy as np
from qfort.v12.design import grid
from qfort.v12.training import train

def test_grid():
    keys=list(grid((101,), "pilot"))
    assert len(keys)==28
    assert len({tuple(k) for k in keys})==28

def test_clean_controls():
    g=torch.Generator().manual_seed(101)
    x=torch.randn(40,4,generator=g)
    y=torch.arange(40)%2
    pools=[np.arange(20),np.arange(20,40)]
    for obj in ("ce","fedlc_floor","inheritance_control"):
        key=[101,.1,obj,"fedavg",0,"clean",0.,"mlp"]
        model,trace=train({"train":(x,y)},pools,[],[],key,2,1,1,.03)
        assert sum(trace[0]["exposure"])==40
        assert torch.isfinite(model(x)).all()

import numpy as np
import torch
import pytest
from qfort.v09b.training import METHODS,local_epoch

@pytest.mark.parametrize("method",METHODS)
def test_absent_class(method):
    x=torch.randn(12,4);y=torch.tensor([0]*8+[1]*4)
    model=torch.nn.Linear(4,3)
    state,e,steps=local_epoch(model,x,y,np.arange(12),3,method,101,.03)
    assert sum(e)==12 and e[2]==0 and steps==1
    assert all(torch.isfinite(v).all() for v in state.values())

def test_grid():
    from qfort.v09b.launch import keys
    assert len(keys([101]))==32

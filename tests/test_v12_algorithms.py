import numpy as np
import pytest
import torch
from qfort.v12.fedlc import calibrated_loss
from qfort.v12.boba import aggregate

def test_zero_margin():
    z=torch.tensor([[1.,2.],[2.,1.]])
    y=torch.tensor([0,1])
    assert torch.allclose(calibrated_loss(z,y,[1,9],0),torch.nn.functional.cross_entropy(z,y))

def test_margin_and_gradient():
    z=torch.zeros((1,2),requires_grad=True)
    loss=calibrated_loss(z,torch.tensor([0]),[1,16])
    assert torch.allclose(loss,torch.nn.functional.softplus(torch.tensor(.5)))
    loss.backward()
    assert torch.isfinite(z.grad).all()

def test_absent_class_rejected():
    with pytest.raises(ValueError):
        calibrated_loss(torch.zeros((1,2)),torch.tensor([0]),[1,0])

def test_affine_clean():
    g=np.eye(3)
    x=np.vstack([g,g])
    out,info=aggregate(x,g,[1,1,1],0)
    assert np.allclose(out,x.mean(0))
    assert len(info["accepted"])==6

def test_missing_reference_rejected():
    with pytest.raises(ValueError):
        aggregate(np.vstack([np.eye(3)]*2),np.eye(3),[1,0,1],0)

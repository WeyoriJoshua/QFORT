import torch
import pytest
from qfort.v09.learnability import objective,METHODS

@pytest.mark.parametrize("method",METHODS[:-1])
def test_objective_finite_gradient(method):
    z=torch.tensor([[1.,0.],[0.,1.],[.2,.3]],requires_grad=True)
    loss=objective(z,torch.tensor([0,0,1]),torch.tensor([2.,1.]),method)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()

def test_balanced_softmax_equal_prior():
    z=torch.tensor([[1.,0.],[0.,1.]])
    y=torch.tensor([0,1]);c=torch.ones(2)
    assert torch.allclose(objective(z,y,c,"ce"),objective(z,y,c,"balanced_softmax"))

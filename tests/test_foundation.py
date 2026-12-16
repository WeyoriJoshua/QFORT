import math
import numpy as np
import pytest
import torch
from qfort.aggregate import aggregate, representation_pair
from qfort.models import Detector
from qfort.partition import partition, prepare, concentration
from qfort.run import synthetic


def test_split_and_partition():
    _,y,train,ref,test,classes,audit=prepare(synthetic(2026),17,100)
    rare=classes.index("rare")
    p,h=partition(train,y,4,.5,rare,1,17)
    assert set(np.concatenate(p))==set(train)
    assert len(set(np.concatenate(p)))==len(train)
    assert not set(train)&set(ref) and not set(train)&set(test) and not set(ref)&set(test)
    assert concentration(p,y,rare)==pytest.approx(1.0)
    assert np.array_equal(partition(train,y,4,.5,rare,1,17)[0][0],p[0])


def test_periodic_model_and_circular_aggregate():
    m=Detector(16,3,"periodic")
    x=torch.randn(10,16)
    before=m(x).detach()
    with torch.no_grad():
        m.theta[0]+=2*math.pi
    torch.testing.assert_close(before,m(x),atol=1e-6,rtol=1e-6)
    base={"theta":torch.tensor([0.])}
    states=[{"theta":torch.tensor([.3])},{"theta":torch.tensor([.4])}]
    a=aggregate(states,base,[1,1],"circular")
    b=aggregate(representation_pair(states),base,[1,1],"circular")
    torch.testing.assert_close(a["theta"],b["theta"],atol=1e-6,rtol=1e-6)
    c=aggregate(representation_pair(states),base,[1,1],"fedavg")
    assert not torch.allclose(c["theta"],a["theta"])


def test_quantum_prediction_and_gradient():
    pytest.importorskip("pennylane")
    m=Detector(16,3,"quantum",qubits=2,depth=1)
    x=torch.randn(5,16)
    before=m(x).detach()
    m(x).sum().backward()
    assert torch.isfinite(m.theta.grad).all()
    with torch.no_grad():
        m.theta[0,0,0]+=2*math.pi
    torch.testing.assert_close(before,m(x),atol=1e-6,rtol=1e-6)

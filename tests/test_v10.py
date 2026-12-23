import numpy as np
import pytest
from qfort.v10.design import allocation,grid
from qfort.v10.training import krum

def test_allocation():
    c=np.array([[10,10],[20,0],[20,0]])
    q=allocation(c,1)
    assert np.allclose(q.sum(1),1)
    assert np.all(q[c==0]==0)
    assert np.isclose(c.sum(1)@q[:,1],20)

def test_krum():
    u=np.array([[0.],[.1],[.2],[.3],[100.]])
    s,w=krum(u,1)
    assert w[-1]==0 and np.isclose(w.sum(),1)
    with pytest.raises(ValueError): krum(u,2)

def test_grid():
    keys=list(grid([101],"pilot"))
    assert len(keys)==len(set(map(tuple,keys)))
    assert all(10>=2*k[4]+3 for k in keys if k[3] in ("krum","multikrum"))

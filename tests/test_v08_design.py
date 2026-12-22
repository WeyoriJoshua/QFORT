import numpy as np
import pytest
from qfort.v08.design import specialist_partition, reference_subset, fault_clients
from qfort.v08.reference_aggregation import fltrust_step


def test_partition():
    y=np.array([1]*100+[0]*900)
    for share in [.1,.4,.7,1.]:
        pools,counts=specialist_partition(y,1,share,101)
        assert all(len(p)==100 for p in pools)
        np.testing.assert_array_equal(np.sort(np.concatenate(pools)),np.arange(len(y)))
        assert counts[0]==round(100*share)
        np.testing.assert_array_equal(counts,[sum(y[p]==1) for p in pools])
    with pytest.raises(ValueError):
        specialist_partition(np.ones(100,dtype=int),1,1,101)


def test_reference():
    y=np.array([1]*100+[0]*900)
    previous=set()
    for coverage in [0,.25,.5,1]:
        ids=reference_subset(y,1,100,40,coverage,101)
        assert len(np.unique(ids))==100
        target=set(ids[y[ids]==1])
        assert len(target)==40*coverage
        assert previous <= target
        previous=target
    with pytest.raises(ValueError):
        reference_subset(y,1,1000,40,1,101)


def test_faults():
    a=fault_clients(10,2,0,101)
    assert len(set(a))==2 and 0 not in a


def test_fltrust_kernel():
    step,w=fltrust_step([[2,0],[-2,0],[0,0],[1,1]],[1,0])
    assert w[1]==w[2]==0
    assert w.sum()==pytest.approx(1)
    assert np.linalg.norm(step)<=1+1e-12
    np.testing.assert_allclose(fltrust_step([[2,0]],[1,0])[0],[1,0])
    np.testing.assert_allclose(fltrust_step([[-2,0]],[1,0])[0],[0,0])
    np.testing.assert_allclose(fltrust_step([[2,0]],[0,0])[0],[0,0])

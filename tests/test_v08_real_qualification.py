import numpy as np
import pytest
from qfort.v08.real_qualification import consistent_sample

def test_consistent_sample():
    h=np.array([[2,0],[1,1],[0,3],[4,0],[0,2]])
    a=consistent_sample(h,np.arange(5),[2,2],101)
    assert set(a[:,0])=={0,2,3,4}
    assert len(np.unique(a[:,0]))==4
    with pytest.raises(ValueError):
        consistent_sample(h,np.arange(5),[3,2],101)

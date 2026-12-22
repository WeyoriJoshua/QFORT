import numpy as np
from qfort.v08.campaign import matrix,operational

def test_matrix():
    keys=list(matrix())
    assert len(keys)==720
    assert len(set(keys))==720
    assert sum(k[3]=="fedavg" for k in keys)==80

def test_operational():
    z=np.array([[3.,0.],[0.,3.]])
    y=np.array([0,1])
    r=operational(z,z,y,y,2,0,1)
    assert r["raw"]["macro_f1"]==1
    assert r["operating_points"][0]["test"]["fpr"]==0
    assert r["operating_points"][0]["test"]["rare_recall"]==1

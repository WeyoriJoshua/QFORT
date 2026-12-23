import numpy as np
from qfort.v09.evidence import metrics

def test_perfect_metrics():
    z=np.array([[3.,0.],[0.,3.]])
    y=np.array([0,1])
    m=metrics(z,z,y,y,2,0,1)
    assert m["raw"]["per_class_precision"]==[1.,1.]
    assert m["raw"]["per_class_f1"]==[1.,1.]
    assert m["target_average_precision"]==1.
    assert m["operating_points"][0]["test"]["gate"]

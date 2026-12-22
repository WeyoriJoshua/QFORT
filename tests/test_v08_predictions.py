import numpy as np
from qfort.v08.predictions import save_predictions,recompute
from qfort.v08.campaign import operational

def test_prediction_roundtrip(tmp_path):
    z=np.array([[3.,0.],[0.,3.]])
    y=np.array([0,1])
    p=tmp_path/"scores.npz"
    save_predictions(p,z,z,y,y)
    assert recompute(p,2,0,1)==operational(z,z,y,y,2,0,1)

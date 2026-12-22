import numpy as np
import pytest
from qfort.v08.transformed import transform_roles

def test_transformed_roles():
    z,s=transform_roles({"train":np.array([[0.],[2.]]),"test":np.array([[3.]])})
    np.testing.assert_allclose(z["train"],[[-1.],[1.]])
    with pytest.raises(ValueError):
        transform_roles({"train":np.array([[0.],[2.]]),"test":np.array([[2.]])})

def test_training_cell():
    import torch
    from qfort.v08.training import train_cell
    x=torch.arange(80,dtype=torch.float32).reshape(20,4)/80
    y=torch.arange(20)%2
    pools=[np.arange(i,i+2) for i in range(0,20,2)]
    for method in ("fedavg","fltrust_style","qfort_adaptive","median","geomedian"):
        model,trace=train_cell(x,y,pools,x,y,x,y,1,2,[1],method,101,rounds=1)
        assert len(trace)==1
        assert all(torch.isfinite(p).all() for p in model.parameters())

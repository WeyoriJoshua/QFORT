import numpy as np
import pytest
from qfort.v08.qualification import qualify_roles, qualify_unique_training_groups
from qfort.v08.preservation import target_loss, removal_effect
from qfort.v08.statistics import paired_summary


def test_group_guard():
    g=np.array([1,1,2,3])
    assert qualify_roles(g,{"train":[0,1],"test":[2,3]})["train"]["groups"]==1
    with pytest.raises(ValueError):
        qualify_roles(g,{"train":[0],"test":[1]})
    with pytest.raises(ValueError):
        qualify_unique_training_groups(g,[0,1])
    assert qualify_unique_training_groups(g,[0,2])["groups"]==2


def test_predictive_removal():
    result=removal_effect([[2.], [0.]], [.5,.5], 0,
                          lambda step: np.array([[0.,step[0]]]), [1],1)
    assert result["loss_increase"]>0
    assert target_loss([[1000.,1000.]],[1],1)==pytest.approx(np.log(2))
    with pytest.raises(ValueError):
        target_loss([[0.,1.]],[0],1)


def test_seed_summary():
    r=paired_summary([2,3,4],[1,2,3],draws=100)
    assert r["mean_difference"]==1
    assert r["bootstrap_percentile_95"]==[1,1]
    with pytest.raises(ValueError):
        paired_summary([1],[0])

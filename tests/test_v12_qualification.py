import numpy as np
from qfort.v12.qualification import boba_preflight

def test_complete_simplex():
    r=boba_preflight(20,4,[1]*8,np.eye(8))
    assert r["necessary_checks_pass"]
    assert not r["theoretical_guarantee"]

def test_missing_class():
    assert not boba_preflight(20,4,[1,0,1],np.eye(3))["necessary_checks_pass"]

def test_dimension():
    assert not boba_preflight(10,2,[1]*8,np.eye(8))["necessary_checks_pass"]

def test_rank():
    assert not boba_preflight(20,4,[1]*8,np.ones((8,8)))["necessary_checks_pass"]

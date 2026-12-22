import pytest
from qfort.v08.analysis import interactions
from qfort.v08.invariance import quantum_control,classical_control

def test_equivalence():
    q=quantum_control()
    assert q["probability_error"]<1e-14
    assert q["raw_trust"]<1e-10
    c=classical_control()
    assert c["output_error"]<1e-12 and c["parameter_distance"]>0

def test_interactions():
    rows=[]
    for seed in (101,103):
        for fault in (0,2):
            for share in (.1,1.):
                for coverage in (0.,1.):
                    rows.append({"key":[seed,share,fault,"fltrust_style",coverage],"metrics":{"target_loss":share*(1-coverage),"raw":{"macro_f1":.5},"operating_points":[{"test":{"rare_recall":.2}}]}})
    r=interactions({"rows":rows,"reference_independent_reuse":[]})
    assert r[0]["contrast"]["mean_difference"]==pytest.approx(.9)
    assert r[1]["contrast"]["mean_difference"]==0

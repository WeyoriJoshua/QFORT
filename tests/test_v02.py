import math
import numpy as np
import pytest
import torch

from qfort.run import synthetic
from qfort.v02.data import group_table,split_groups,client_pools
from qfort.v02.model import parity_report
from qfort.v02.aggregation import cap_weights,evidence,select
from qfort.v02.runner import matched_reference,plan,PROFILES
from qfort.v02.io import write_json,seal,verify


def test_group_split_and_multiplicity():
    import pandas as pd
    f=synthetic(2026)
    f=pd.concat([f,f.iloc[:20]],ignore_index=True)
    t,a=group_table(f)
    assert a["consistent_rows"]==len(f)
    assert a["unique_consistent_groups"]==len(f)-20
    _,ys,g,r,a=split_groups(t,17,dict(train=1000,validation=1000,reference=1000,test=1000))
    assert sum(map(len,g.values()))==len(f)
    for i,k in enumerate(g):
        for l in list(g)[i+1:]:
            assert not np.intersect1d(g[k],g[l]).size
    p,h=client_pools(g["train"],ys["train"],4,.5,r[0],2,17)
    for i in range(len(p)):
        for j in range(i):
            assert not np.intersect1d(g["train"][p[i]],g["train"][p[j]]).size


def test_matched_conditions():
    t,_=group_table(synthetic(2026))
    _,y,g,r,_=split_groups(t,17,PROFILES["smoke"]["caps"])
    a,b=matched_reference(g["reference"],y["reference"],r[0],17)
    assert len(a)==len(b)
    assert r[0] in y["reference"][a] and r[0] not in y["reference"][b]
    scenarios=plan(17,PROFILES["smoke"],g["train"],y["train"],r)
    assert scenarios[2][-1]==scenarios[3][-1]
    for p,q in zip(scenarios[2][1],scenarios[3][1]):
        assert np.array_equal(p,q)


def test_selective_weight_cap_and_missing_evidence():
    w=cap_weights([10,2,1,0],.5)
    assert w.sum()==pytest.approx(1) and max(w)<=.5+1e-12
    assert cap_weights([1,0,0,0],.5) is None
    ev=evidence([1,1,1],[0,0,0],2)
    assert ev["coverage"]==.5
    base={"theta":torch.zeros(1)}
    states=[{"theta":torch.tensor([.2])} for _ in range(4)]
    result,w,d,fallback=select(states,base,[1]*4,[ev]*4,"easa")
    assert d==["defer"]*4 and not fallback
    states[0]["theta"]+=2*math.pi
    other,_,_,_=select(states,base,[1]*4,[ev]*4,"easa")
    torch.testing.assert_close(result["theta"],other["theta"],atol=1e-6,rtol=1e-6)


def test_exact_circuit_parity():
    pytest.importorskip("pennylane")
    assert len(parity_report())==4


def test_archive_bytes(tmp_path):
    write_json(tmp_path/"a.json",{"a":1})
    seal(tmp_path)
    verify(tmp_path)
    (tmp_path/"a.json").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(tmp_path)

def test_concentration_isolates_non_target_groups():
    t,_=group_table(synthetic(2026))
    _,y,g,r,_=split_groups(t,17,PROFILES["smoke"]["caps"])
    a,_=client_pools(g["train"],y["train"],4,.5,r[0],4,128)
    b,_=client_pools(g["train"],y["train"],4,.5,r[0],2,128)
    for p,q in zip(a,b):
        assert np.array_equal(p[y["train"][p]!=r[0]],q[y["train"][q]!=r[0]])


def test_all_deferred_attenuates_absolute_step():
    base={"a":torch.zeros(1)}
    states=[{"a":torch.ones(1)} for _ in range(4)]
    ev=evidence([0,0,0],[0,0,0],2)
    result,w,d,f=select(states,base,[1]*4,[ev]*4,"easa")
    assert result["a"].item()==pytest.approx(.35)
    assert w.sum()==pytest.approx(.35)

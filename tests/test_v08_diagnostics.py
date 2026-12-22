import numpy as np
import pytest
from qfort.v08.diagnostics import total_variation, trust_gap, concentration, specialist_removal


def test_tv_bound_and_attainment():
    p, q = [.7,.3], [.2,.8]
    assert total_variation(p,q) == pytest.approx(.5)
    assert trust_gap(p,q,[1,0]) == pytest.approx(.5)
    assert trust_gap(p,p,[1,0]) == 0
    rng = np.random.default_rng(8)
    for _ in range(100):
        p,q = rng.dirichlet(np.ones(8), size=2)
        assert trust_gap(p,q,rng.random(8)) <= total_variation(p,q)+1e-12


def test_concentration():
    assert concentration([1]*10) == pytest.approx(0)
    assert concentration([1]+[0]*9) == pytest.approx(1)
    with pytest.raises(ValueError):
        concentration([0,0])


def test_removal():
    full, excluded = specialist_removal([[2,0],[0,2]], [.25,.75], 0)
    np.testing.assert_allclose(full,[.5,1.5])
    np.testing.assert_allclose(excluded,[0,2])
    with pytest.raises(ValueError):
        specialist_removal([[2,0],[0,2]], [1,0], 0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        total_variation([.2,.2],[.5,.5])
    with pytest.raises(ValueError):
        trust_gap([1],[1],[2])

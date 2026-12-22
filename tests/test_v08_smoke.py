from qfort.v08.smoke import run

def test_synthetic_matrix():
    a=run()
    assert len(a)==64
    assert len({(r["share"],r["coverage"],r["faults"],r["method"]) for r in a})==64
    assert all(r["target_loss"]>=0 for r in a)
    assert a==run()

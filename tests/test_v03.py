"""Unit checks for the v0.3 aggregation contract; no real dataset required."""
import math
import unittest
import numpy as np

from qfort.v03.aggregation import Config, METHODS, aggregate, capped_probability, evidence


class TestQfortAggregation(unittest.TestCase):
    def test_projection(self):
        p=capped_probability([100,1,1,1,1],.4)
        self.assertAlmostEqual(p.sum(),1)
        self.assertLessEqual(p.max(),.4+1e-12)
        self.assertTrue((p>0).all())

    def test_missing_is_unknown_not_harm(self):
        e=evidence([1,1,1],[0,0,0],2)
        self.assertEqual(e["coverage"],.5)
        self.assertIsNone(e["class_evidence"][1]["mean"])
        self.assertGreater(e["mean"],0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            evidence([1,2],[0],2)
        with self.assertRaises(ValueError):
            evidence([float("nan")],[0],2)
        with self.assertRaises(ValueError):
            aggregate([[float("inf")]], [False], [evidence([],[],2)])

    def test_no_structural_freeze(self):
        e=evidence([-2,-2,-2],[0,0,0],2)
        s,r=aggregate(np.ones((10,2)),[False,False],[e]*10)
        self.assertTrue(r["fallback"])
        self.assertFalse(r["zero_step"])
        np.testing.assert_allclose(r["weights"],.1)

    def test_no_evidence_uniform_fallback(self):
        e=evidence([],[],2)
        s,r=aggregate(np.ones((4,2)),[False,False],[e]*4)
        self.assertEqual(r["fallback_reason"],"unknown")
        np.testing.assert_allclose(s,[1,1])

    def test_specialist_bonus(self):
        specialist=evidence([1]*12+[-1]*12,[0]*12+[1]*12,2)
        neutral=evidence([0]*24,[0]*12+[1]*12,2)
        d=np.ones((5,1))
        a,ra=aggregate(d,[False],[specialist]+[neutral]*4,"qfort")
        b,rb=aggregate(d,[False],[specialist]+[neutral]*4,"qfort_no_specialist")
        self.assertGreater(ra["weights"][0],rb["weights"][0])

    def test_geometry(self):
        d=np.array([[.1,.5],[-.4,.2],[.2,-.5],[.3,.1]])
        e=[evidence([.1,.2,.3],[0,0,0],2)]*4
        s,r=aggregate(d,[True,False],e)
        shifted=d.copy();shifted[0,0]+=2*math.pi
        t,u=aggregate(shifted,[True,False],e)
        np.testing.assert_allclose(s,t,atol=1e-12)
        np.testing.assert_allclose(r["weights"],u["weights"])
        b,_=aggregate(shifted,[True,False],e,"qfort_euclidean")
        self.assertGreater(np.max(np.abs(s-b)),1e-3)

    def test_direct_bounds_large_outliers(self):
        rng=np.random.default_rng(33);d=rng.normal(size=(10,25))
        d[0]*=1e6
        ev=[evidence([2]*10,[0]*10,2)]+[evidence([-2]*10,[0]*10,2)]*9
        s,r=aggregate(d,np.zeros(25,dtype=bool),ev)
        self.assertLessEqual(r["radius"],Config().radius_ceiling)
        self.assertLessEqual(r["max_weight"],.2+1e-12)
        self.assertGreaterEqual(r["min_weight"],.025-1e-12)
        self.assertLessEqual(max(r["contribution_norms"]),r["max_direct_bound"]+1e-12)
        self.assertLessEqual(np.linalg.norm(s),r["radius"]+1e-12)
        _,a=aggregate(d,np.zeros(25,dtype=bool),ev,"qfort_no_clip")
        self.assertIsNone(a["max_direct_bound"])

    def test_randomized_invariants(self):
        rng=np.random.default_rng(107)
        for _ in range(50):
            n=int(rng.integers(4,20))
            d=rng.normal(size=(n,12))*rng.uniform(.01,30)
            mask=rng.random(12)<.3
            ev=[evidence(rng.normal(size=12),np.repeat([0,1,2],4),3) for _ in d]
            for method in METHODS:
                s,r=aggregate(d,mask,ev,method)
                self.assertTrue(np.isfinite(s).all())
                self.assertAlmostEqual(sum(r["weights"]),1)
                self.assertGreaterEqual(r["min_weight"],.25/n-1e-12)
                self.assertLessEqual(r["max_weight"],2/n+1e-12)
                if r["clipped"]:
                    self.assertLessEqual(max(r["contribution_norms"]),r["max_direct_bound"]+1e-9)


class TestTorchIntegration(unittest.TestCase):
    def test_weighted_population_metrics_and_state_adapter(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch absent in this environment")
        from qfort.v03.runner import weighted_metrics, aggregate_states, NEW_METHODS
        self.assertEqual(sum(map(len,NEW_METHODS.values()))*3*8,552)
        labels=np.array([0,0,1])
        logits=torch.tensor([[3.,0.],[0.,3.],[0.,3.]])
        r=weighted_metrics(logits,labels,np.array([9,1,2]),[1],2,0)
        self.assertEqual(r["confusion"],[[9,1],[0,2]])
        self.assertAlmostEqual(r["binary_fpr"],.1)
        self.assertAlmostEqual(r["binary_tpr"],1)
        base={"theta":torch.zeros(1), "w":torch.zeros(1)}
        states=[{"theta":torch.tensor([.2]),"w":torch.tensor([.1])} for _ in range(4)]
        ev=[evidence([1,1,1],[0,0,0],2)]*4
        other,_=aggregate_states(states,base,ev,"qfort",Config())
        states[0]["theta"]+=2*math.pi
        shifted,_=aggregate_states(states,base,ev,"qfort",Config())
        torch.testing.assert_close(other["theta"],shifted["theta"],atol=1e-6,rtol=1e-6)


if __name__=="__main__":
    unittest.main()

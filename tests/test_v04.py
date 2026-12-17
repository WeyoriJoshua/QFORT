"""Fast no-training checks for geometry, operating points, and data isolation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from qfort.v04.aggregation import aggregate, evidence
from qfort.v04.calibration import choose_threshold, classify, evaluate
from qfort.v04.data import (FEATURES, SMOKE, synthetic_store, outer_split, seed_design,
                            population_sample, write_cache, qualify)
from qfort.v02.io import verify, read_json


class V04Tests(unittest.TestCase):
    def test_zero_residual_radius(self):
        x=np.array([[0.,0.],[0.,0.],[0.,0.],[.3,.2],[.4,.1]])
        y=x.copy();y[0,0]=np.float32(2*np.pi)
        ev=[evidence([1,1,1],[0,0,0],2)]*len(x)
        a,la=aggregate(x,[True,False],np.ones(5),ev)
        b,lb=aggregate(y,[True,False],np.ones(5),ev)
        self.assertLess(abs(la["radius"]-lb["radius"]),1e-6)
        self.assertLess(np.linalg.norm(a-b),1e-6)
        self.assertLessEqual(max(la["contribution_norms"]),la["max_direct_bound"]+1e-12)

    def test_unknown_and_adverse(self):
        d=np.array([[1.,0.],[-1.,0.],[0.,2.],[0.,-2.]])
        for ev,reason in [(evidence([],[],2),"unknown"),
                          (evidence([-1,-1,-1],[0,0,0],2),"adverse")]:
            v,log=aggregate(d,[False,False],[1,1,1,1],[ev]*4)
            self.assertTrue(log["fallback"])
            self.assertEqual(log["fallback_reason"],reason)
            self.assertTrue(np.allclose(log["weights"],.25))
            self.assertLessEqual(np.linalg.norm(v),log["radius"]+1e-12)

    def test_weighted_threshold_and_ties(self):
        z=np.array([[0.,v] for v in [0,1,2,2,3,4]],dtype=float)
        y=np.array([0,0,0,0,0,1]);w=np.array([5,2,1,1,1,3])
        t=choose_threshold(z,y,w,0,.1)
        self.assertAlmostEqual(t["calibration_fpr"],.1)
        self.assertEqual(t["threshold"],2.)
        np.testing.assert_array_equal(classify(z,0,t["threshold"]),[0,0,0,0,1,1])
        d=evaluate(z,y,w,0,[1],t["threshold"],ranks=True)
        self.assertAlmostEqual(d["fpr"],.1)
        self.assertAlmostEqual(d["tpr"],1.)
        self.assertAlmostEqual(d["precision"],.75)
        self.assertLessEqual(choose_threshold(z,y,w,0,.01)["calibration_fpr"],.01)

    def test_fixed_isolated_holdout(self):
        s=synthetic_store();splits=outer_split(s)
        ids=np.concatenate(list(splits.values()))
        self.assertEqual(len(np.unique(ids)),len(s.y))
        a=seed_design(s,splits,101,SMOKE)
        train,val,_,target,specs,_,_=a
        self.assertTrue(set(train)<=set(splits["train"]))
        self.assertTrue(set(val)<=set(splits["validation"]))
        for name,pools,holders,ref,_,_,_ in specs:
            self.assertTrue(set(ref)<=set(splits["reference"]))
            self.assertEqual(len(np.unique(np.concatenate(pools))),len(train))
            if name=="stale_missing":
                self.assertFalse(np.any(s.y[ref]==target))
        self.assertTrue(qualify(s,SMOKE)["dataset_qualified"])

    def test_population_weights(self):
        s=synthetic_store();splits=outer_split(s)
        ids,w,a=population_sample(s,splits["test"],500,1)
        self.assertTrue(all(x["exact"] for x in a))
        self.assertEqual(w.sum(),s.count[splits["test"]].sum())
        ids,w,a=population_sample(s,splits["test"],5,1)
        self.assertEqual(len(ids),20)
        self.assertTrue(all(x["certainty_groups"]==1 for x in a))
        for c in range(len(s.classes)):
            candidates=splits["test"][s.y[splits["test"]]==c]
            top=candidates[np.lexsort((candidates,-s.count[candidates]))[0]]
            self.assertIn(top,ids)
            self.assertEqual(w[np.flatnonzero(ids==top)[0]],s.count[top])

    def test_quantum_campaign_integration(self):
        # Executed on the repository's pinned training environment (also CI).
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed in this validation environment")
        from qfort.v04.runner import campaign, tensors, expected_count
        from qfort.v04.data import PROFILE
        from qfort.v04.aggregation import Config
        self.assertEqual(expected_count(SMOKE),72)
        self.assertEqual(expected_count(PROFILE),1020)
        torch.set_num_threads(1)
        s=synthetic_store();splits=outer_split(s)
        train,val,rare,target,specs,scaler,_=seed_design(s,splits,101,SMOKE)
        x,y=tensors(s,train,scaler);xv,yv=tensors(s,val,scaler)
        ci,cw,_=population_sample(s,splits["calibration"],20,10)
        ti,tw,_=population_sample(s,splits["test"],20,11)
        xc,yc=tensors(s,ci,scaler);xt,yt=tensors(s,ti,scaler)
        spec=next(a for a in specs if a[0]=="stale_missing")
        out=campaign("quantum","qfort",101,SMOKE,spec,s,train,
                     {"lr":.003,"objective":"standard"},scaler,rare,target,
                     x,y,(xv,yv),(xc,yc.numpy(),cw),(xt,yt.numpy(),tw),(xt,yt),Config())
        self.assertEqual(len(out["trajectory"]),2)
        self.assertEqual(len(out["calibrated_test"]),2)
        for row in out["calibrated_test"]:
            self.assertLessEqual(row["calibration"]["calibration_fpr"],
                                 row["calibration"]["target_fpr"]+1e-12)
            self.assertTrue(0<=row["test"]["fpr"]<=1)

    def test_chunked_grouping_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"input.csv";target=Path(tmp)/"cache"
            values=[(1,"benign"),(2,"attack"),(1,"benign"),(3,"benign"),(3,"attack"),(2,"attack")]
            frame=pd.DataFrame([{**dict.fromkeys(FEATURES,i),"Attack":label,"Label":int(label!="benign")}
                                for i,label in values])
            frame.to_csv(path,index=False)
            write_cache(path,dict(rows_observed=6,observed_sha256="test"),target,chunksize=2)
            verify(target);audit=read_json(target/"audit.json")
            self.assertEqual(audit["raw_rows"],6)
            self.assertEqual(audit["conflicting_rows"],2)
            self.assertEqual(audit["unique_consistent_groups"],2)
            np.testing.assert_array_equal(np.load(target/"counts.npy"),[2,2])


if __name__=="__main__":
    unittest.main()

"""Regression tests for conflict-inclusive preparation and anchored geometry."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qfort.v05.data import (FEATURES,SMOKE,PROFILE,outer_split,seed_design,synthetic_store,
                            population_sample,write_cache,histogram_audit,qualify)
from qfort.v05.aggregation import aggregate,evidence,MAX_BLEND
from qfort.v05.evaluation import threshold,evaluate,evaluate_views,ratio_se
from qfort.v02.io import read_json,verify


class V05Tests(unittest.TestCase):
    def test_chunked_ambiguity_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"input.csv";target=Path(tmp)/"cache"
            values=[(1,"benign"),(2,"attack"),(1,"benign"),(3,"benign"),(3,"attack"),(2,"attack")]
            pd.DataFrame([{**dict.fromkeys(FEATURES,x),"Attack":y,"Label":int(y!="benign")} for x,y in values]).to_csv(path,index=False)
            write_cache(path,dict(rows_observed=6,observed_sha256="test"),target,chunksize=2)
            verify(target);audit=read_json(target/"audit.json")
            self.assertEqual(audit["rows"],6)
            self.assertEqual(audit["groups"],3)
            self.assertEqual(audit["ambiguous_groups"],1)
            self.assertEqual(audit["ambiguous_rows"],2)
            self.assertAlmostEqual(audit["empirical_multiclass_accuracy_ceiling"],5/6)
            np.testing.assert_array_equal(np.load(target/"histograms.npy").sum(0),[3,3])

    def test_outer_group_splits_and_mass(self):
        s=synthetic_store();a=outer_split(s);b=outer_split(s)
        np.testing.assert_array_equal(np.sort(np.concatenate(list(a.values()))),np.arange(len(s.hist)))
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
            self.assertTrue((s.hist[a[k]].sum(0)>0).all())
        np.testing.assert_array_equal(sum(s.hist[ids].sum(0) for ids in a.values()),s.hist.sum(0))
        self.assertTrue(qualify(s,SMOKE)["qualified"])

    def test_mixed_group_client_isolation(self):
        s=synthetic_store();sp=outer_split(s);train,val,rare,target,specs,_,audit=seed_design(s,sp,101,SMOKE)
        self.assertTrue(audit["co_moved_non_target_rows"]>0)
        self.assertTrue(set(train[:,0])<=set(sp["train"]))
        ref_lengths=[]
        for name,pools,holders,ref,_,_ in specs:
            np.testing.assert_array_equal(np.sort(np.concatenate(pools)),np.arange(len(train)))
            unique=[np.unique(train[p,0]) for p in pools]
            self.assertEqual(len(np.unique(np.concatenate(unique))),sum(map(len,unique)))
            if name!="non_iid_clean":
                self.assertEqual(sum(bool(np.any(train[p,1]==target)) for p in pools),2)
            if "missing" in name:
                self.assertFalse(np.any(ref[:,1]==target))
            ref_lengths.append(len(ref))
            self.assertEqual(len(np.unique(ref,axis=0)),len(ref))
        self.assertEqual(len(set(ref_lengths)),1)

    def test_population_exact_and_poststratified_mass(self):
        s=synthetic_store();sp=outer_split(s)
        for cap in (5,500):
            pairs,w,count,pi,audit=population_sample(s,sp["test"],cap,1)
            np.testing.assert_allclose(np.bincount(pairs[:,1],weights=w,minlength=4),s.hist[sp["test"]].sum(0))
            self.assertTrue((w>0).all())
            self.assertEqual(len(np.unique(pairs,axis=0)),len(pairs))
            np.testing.assert_array_equal(count,s.hist[pairs[:,0],pairs[:,1]])
            self.assertTrue(np.all((pi>0)&(pi<=1)))
            if cap==500:
                self.assertTrue(all(v["exact"] for v in audit))
                np.testing.assert_array_equal(w,count)

    def test_capped_anchor_and_evidence_quality(self):
        d=np.random.default_rng(1).normal(size=(10,7));counts=np.r_[200,90,10,20,40,50,70,12,33,8]
        mask=np.array([1,0,1,0,0,0,0],dtype=bool)
        full=[evidence(np.ones(40),np.repeat(np.arange(4),10),4)]*10
        missing=[evidence(np.ones(10),np.zeros(10,dtype=int),4)]*10
        unknown=[evidence([],[],4)]*10
        for ev in (full,missing,unknown):
            step,l=aggregate(d,mask,counts,ev)
            w=np.array(l["weights"]);anchor=np.array(l["anchor_weights"]);lam=l["blend"]
            self.assertLessEqual(lam,MAX_BLEND)
            self.assertAlmostEqual(w.sum(),1)
            self.assertLessEqual(w.max(),.2+1e-12)
            self.assertTrue(np.all(w>=(1-lam)*anchor-1e-12))
            self.assertLessEqual(np.linalg.norm(step),l["radius"]+1e-12)
        _,a=aggregate(d,mask,counts,full);_,b=aggregate(d,mask,counts,missing);_,c=aggregate(d,mask,counts,unknown)
        self.assertGreater(a["blend"],b["blend"])
        self.assertEqual(c["blend"],0)
        self.assertTrue(c["fallback"])
        np.testing.assert_allclose(c["weights"],c["anchor_weights"])

    def test_periodicity_and_zero_median(self):
        x=np.array([[0.,0.],[0.,0.],[0.,0.],[.3,.2],[.4,.1]])
        y=x.copy();y[0,0]=np.float32(2*np.pi)
        ev=[evidence([1,1,1],[0,0,0],2)]*len(x)
        a,la=aggregate(x,[True,False],np.ones(5),ev)
        b,lb=aggregate(y,[True,False],np.ones(5),ev)
        self.assertLess(abs(la["radius"]-lb["radius"]),1e-6)
        self.assertLess(np.linalg.norm(a-b),1e-6)

    def test_calibration_and_uncertainty(self):
        score=np.array([0,1,2,2,3,4.],dtype=float);y=np.array([0,0,0,0,0,1]);w=np.array([5,2,1,1,1,3.])
        t=threshold(score,y,w,0,.1)
        self.assertAlmostEqual(t["calibration_fpr"],.1)
        self.assertEqual(t["threshold"],2)
        pred=(score>t["threshold"]).astype(int)
        a=evaluate(pred,y,w,2,0,[1],score)
        self.assertAlmostEqual(a["fpr"],.1);self.assertAlmostEqual(a["tpr"],1.)
        se=ratio_se(pred,y,w,w,np.ones(len(y)),2,0)
        self.assertEqual(se["fpr_design_se"],0.)
        self.assertEqual(se["tpr_design_se"],0.)
        views=evaluate_views(pred,y,w,np.ones(len(y)),np.array([1,1,0,0,1,0],dtype=bool),2,0,[1])
        self.assertIsNone(views["ambiguous"]["tpr"])
        self.assertIsNone(views["ambiguous"]["rare_recall"])
        self.assertLessEqual(threshold(score,y,w,0,.01)["calibration_fpr"],.01)

    def test_quantum_campaign(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable in this validation environment")
        from qfort.v05.runner import campaign,tensors,expected_count
        from qfort.v05.aggregation import Config
        self.assertEqual(expected_count(PROFILE),500)
        self.assertEqual(expected_count(SMOKE),100)
        torch.set_num_threads(1)
        s=synthetic_store();sp=outer_split(s);train,val,rare,target,specs,scaler,_=seed_design(s,sp,101,SMOKE)
        x,y=tensors(s,train,scaler);xv,yv=tensors(s,val,scaler)
        ci,cw,cc,cp,_=population_sample(s,sp["calibration"],20,10)
        ti,tw,tc,tp,_=population_sample(s,sp["test"],20,11)
        xc,yc=tensors(s,ci,scaler);xt,yt=tensors(s,ti,scaler)
        nlabels=np.count_nonzero(s.hist[ti[:,0]],axis=1)
        spec=next(t for t in specs if t[0]=="reverse_missing")
        obj,pred=campaign("quantum","qfort_adaptive",101,SMOKE,spec,s,{"lr":.003,"objective":"standard"},
            scaler,rare,target,x,y,(xv,yv),(xc,yc.numpy(),cw,cc,cp),(xt,yt.numpy(),tw,tc,tp,1/(tp*nlabels),nlabels>1),(xt,yt),Config())
        self.assertEqual(len(obj["trajectory"]),2)
        self.assertEqual(len(pred["test_score"]),len(ti))
        self.assertEqual(len(obj["calibrated_test"]),2)
        for row in obj["calibrated_test"]:
            self.assertLessEqual(row["calibration"]["calibration_fpr"],row["calibration"]["target_fpr"]+1e-12)


if __name__=="__main__":
    unittest.main()

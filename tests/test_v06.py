import unittest
from pathlib import Path
import tempfile

import pandas as pd

import numpy as np

from qfort.v06.aggregation import aggregate, geometric_median, METHODS
from qfort.v06.protocol import PUBLISHED_COUNTS, PROFILE, MODELS, SCENARIOS
from qfort.v06.audit import check_round, operating_gate, prior_precision, summarize


class TestV06(unittest.TestCase):
    def test_frozen_matrix_and_counts(self):
        self.assertEqual(len(METHODS), 9)
        self.assertEqual(len(PROFILE["seeds"])*len(SCENARIOS)*len(MODELS)*len(METHODS), 900)
        self.assertEqual(sum(PUBLISHED_COUNTS.values()), 37763497)

    def test_robust_controls(self):
        d=np.array([[0.,0.]]*6+[[20.,-20.]]*4)
        counts=np.ones(10);mask=np.zeros(2,dtype=bool);ev=[{}]*10
        for method in ("trimmed_40","geomedian","circular_fedavg","qfort_anchor"):
            step,log=aggregate(d,mask,counts,ev,method)
            check_round(method,log,counts)
            self.assertTrue(np.isfinite(step).all())
            if method in {"trimmed_40","geomedian"}:
                self.assertLess(np.linalg.norm(step),1e-5)
        center,w=geometric_median(np.zeros((10,3)))
        self.assertTrue(np.all(center==0))
        self.assertAlmostEqual(w.sum(),1)

    def test_periodic_controls_and_anchor_bounds(self):
        d=np.array([[3.1,1.],[-3.1,2.],[.2,-1.],[.1,0.]])
        counts=np.array([1,3,2,4]);mask=np.array([True,False]);ev=[{}]*4
        shifted=d.copy();shifted[0,0]+=2*np.pi
        for method in ("circular_fedavg","qfort_anchor"):
            a,log=aggregate(d,mask,counts,ev,method)
            b,_=aggregate(shifted,mask,counts,ev,method)
            self.assertTrue(np.allclose(a,b))
            check_round(method,log,counts)
            if method=="qfort_anchor":
                self.assertLessEqual(max(log["weights"]),.5+1e-12)
                self.assertLessEqual(max(log["contribution_norms"]),.5*log["radius"]+1e-10)
                self.assertLessEqual(np.linalg.norm(a),log["radius"]+1e-10)

    def test_operating_constraints(self):
        self.assertTrue(operating_gate(.01,.8,.5))
        self.assertFalse(operating_gate(.01001,.99,.99))
        self.assertFalse(operating_gate(.005,.79,.9))
        self.assertFalse(operating_gate(.005,.99,.49))
        self.assertFalse(operating_gate(None,.99,.99))
        self.assertAlmostEqual(prior_precision(.8,.01,.01),.008/(.008+.0099))
        self.assertIsNone(prior_precision(0,0,.1))


    def test_report_on_explicit_synthetic_fixture(self):
        from qfort.v02.io import write_json, read_json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root/"data_audit.json", {"class_rows":{"attack":2,"benign":3}})
            write_json(root/"manifest.json", {"profile":"smoke"})
            rows=[]
            for method in METHODS:
                rows.append(dict(seed=101,scenario="non_iid_clean",model="mlp",method=method))
                metrics=dict(tpr=.85, fpr=.008, rare_recall=.6,
                             per_class_recall=[.6,.992], supported_classes=[0,1],
                             class_support=[2.,3.], macro_f1=.7, precision=.98, estimated_rows=5.)
                point=dict(calibration={"target_fpr":.01,"calibration_fpr":.009},
                           test={"flow":metrics,"group_balanced":metrics,"ambiguous":None,"consistent":metrics})
                write_json(root/"seed_101"/"non_iid_clean"/f"mlp_{method}.json",
                           dict(result={"target_class":"attack"},calibrated_test=[point]))
            pd.DataFrame(rows).to_csv(root/"metrics.csv",index=False)
            summarize(root,root/"summary")
            pairs=pd.read_csv(root/"summary"/"paired_operating.csv")
            self.assertEqual(len(pairs),8)
            self.assertFalse(pairs.favorable_detection_tradeoff.any())
            decision=read_json(root/"summary"/"decision.json")
            self.assertFalse(decision["publication_eligible"])
            self.assertTrue(all(x["joint_gate_passes"]==1 for x in decision["method_results"]))

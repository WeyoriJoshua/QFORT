"""Prospective protocol, data integrity, optimizer and audit checks."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd

from qfort.v07.data import (bucket_mask, read_chunks, build_cache, fingerprint_source,
                            source_files, directory_label, identify_layout, CLASS_LAYOUT, verify_source_accounting,
                            validate_headers, physical_csv_rows, class_layout_counts, require_class_counts, release_chunks, count_spec)
from qfort.v07.protocol import (LABEL_MAP, FAMILY_COUNTS, PROFILE, MODELS, METHODS,
                                COMPACT_MODELS, COMPACT_METHODS, VIEWS, CLASS_VIEWS, CLASS_NATIVE_FEATURES, CLASS_NATIVE_COUNTS,
                                CLASS_FAMILY_COUNTS, CLASS_EXPECTED_INVALID_ROWS)
from qfort.v07.audit import check_cell, expected_keys
from qfort.v02.io import read_json
from qfort.v05.evaluation import evaluate_views, threshold
from qfort.v07.protocol import PRIORS


class DataTests(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(LABEL_MAP),34)
        self.assertEqual(sum(FAMILY_COUNTS.values()),46686579)
        self.assertEqual(sum(CLASS_NATIVE_COUNTS.values()),46776700)
        self.assertEqual(sum(CLASS_FAMILY_COUNTS.values()),46776700)
        self.assertEqual(CLASS_EXPECTED_INVALID_ROWS,1040)
        self.assertEqual(count_spec(CLASS_LAYOUT)["raw_family_counts"],CLASS_FAMILY_COUNTS)
        self.assertFalse(count_spec(CLASS_LAYOUT)["published_table3_match"])
        self.assertEqual(len(VIEWS["rich"]),45)
        self.assertEqual(len(VIEWS["compact"]),16)
        self.assertTrue(set(VIEWS["compact"])<set(VIEWS["rich"]))
        self.assertEqual(len(CLASS_NATIVE_FEATURES),39)
        self.assertEqual(len(CLASS_VIEWS["rich"]),38)
        self.assertEqual(len(CLASS_VIEWS["compact"]),15)
        self.assertTrue(set(CLASS_VIEWS["compact"])<set(CLASS_VIEWS["rich"]))
        self.assertNotIn("IAT",CLASS_VIEWS["rich"])
        self.assertIn("Time_To_Live",CLASS_VIEWS["compact"])
        manifest=dict(views=["rich","compact"],profile=PROFILE,
            models={"rich":MODELS,"compact":COMPACT_MODELS},
            methods={"rich":METHODS,"compact":COMPACT_METHODS})
        self.assertEqual(len(expected_keys(manifest)),1600)

    def test_group_bucket_invariant(self):
        x=np.arange(160,dtype=np.float32).reshape(20,8)
        a=bucket_mask(x)
        b=bucket_mask(np.concatenate([x[::-1],x]))
        np.testing.assert_array_equal(a,b[:20][::-1])
        np.testing.assert_array_equal(a,b[20:])

    def test_ingest_cross_shard_conflicting_group(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=np.arange(32,dtype=np.float32).reshape(16,2)
            first=a[bucket_mask(a)][0]
            p=root/"part-a.csv";q=root/"part-b.csv"
            pd.DataFrame([(*first,"BenignTraffic"),(*first,"BenignTraffic")],
                         columns=[" x"," y","label"]).to_csv(p,index=False)
            pd.DataFrame([(*first,"DictionaryBruteForce")],
                         columns=[" x"," y","label"]).to_csv(q,index=False)
            counts={"benign":2,"bruteforce":1}
            with patch("qfort.v07.data.VIEWS",{"test":("x","y")}),                  patch("qfort.v07.data.FAMILY_COUNTS",counts),                  patch("qfort.v07.data.LABEL_MAP",{"BenignTraffic":"benign","DictionaryBruteForce":"bruteforce"}):
                source=fingerprint_source([p,q])
                build_cache([p,q],source,"test",root/"cache")
            hist=np.load(root/"cache"/"histograms.npy")
            np.testing.assert_array_equal(hist,[[2,1]])

    def test_class_directories_recognized(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for label in LABEL_MAP:
                folder=root/("Benign_Final" if label=="BenignTraffic" else label.upper())
                folder.mkdir()
                (folder/"shard.pcap.csv").write_text("x,y\n1,2\n")
            # Fill a recognized folder with enough uniquely named shards.
            for i in range(309-len(LABEL_MAP)):
                (root/"Benign_Final"/f"shard_{i}.pcap.csv").write_text("x,y\n1,2\n")
            paths=source_files(root)
            self.assertEqual(len(paths),309)
            self.assertEqual(identify_layout(paths),CLASS_LAYOUT)
            self.assertEqual(set(map(directory_label,paths)),set(LABEL_MAP))
            (root/"part-extra.csv").write_text("x,y,label\n1,2,BenignTraffic\n")
            with self.assertRaises(ValueError):
                source_files(root)

    def test_class_directory_missing_label_with_header_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"Benign_Final"
            folder.mkdir()
            p=folder/"BenignTraffic.pcap.csv"
            p.write_text(" Protocol type ,Magnitude\n6,10\n")
            chunks=list(read_chunks(p,("Protocol Type","Magnitue"),native_label=directory_label(p)))
            np.testing.assert_array_equal(chunks[0][0],[[6,10]])
            self.assertEqual(chunks[0][1].tolist(),["BenignTraffic"])
            # Filename packaging with no label is not accepted as mixed part format.
            with self.assertRaises(ValueError):
                list(read_chunks(p,("Protocol Type","Magnitue")))

    def test_class_directory_label_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"wrong.pcap.csv"
            p.write_text("x,label\n1,DictionaryBruteForce\n")
            with self.assertRaisesRegex(ValueError,"disagrees"):
                list(read_chunks(p,("x",),native_label="BenignTraffic"))

    def test_class_directory_cache_preserves_conflicts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=np.arange(32,dtype=np.float32).reshape(16,2)
            first=a[bucket_mask(a)][0]
            files=[]
            for folder, n in (("Benign_Final",2),("DictionaryBruteForce",1)):
                target=root/folder;target.mkdir()
                p=target/"shard.pcap.csv";files.append(p)
                vals=[first]*n + ([[np.nan,1.]] if folder=="Benign_Final" else [])
                pd.DataFrame(vals,columns=["x","y"]).to_csv(p,index=False)
            with patch("qfort.v07.data.CLASS_VIEWS",{"test":("x","y")}), patch("qfort.v07.data.CLASS_NATIVE_FEATURES",("x","y")), patch("qfort.v07.data.CLASS_NATIVE_COUNTS",{"BenignTraffic":3,"DictionaryBruteForce":1}), patch("qfort.v07.data.CLASS_EXPECTED_INVALID_ROWS",1), patch("qfort.v07.data.LABEL_MAP",{"BenignTraffic":"benign","DictionaryBruteForce":"bruteforce"}):
                source=fingerprint_source(files)
                self.assertEqual(source["files"][0]["native_label"],"BenignTraffic")
                self.assertEqual(source["files"][0]["name"],"Benign_Final/shard.pcap.csv")
                build_cache(files,source,"test",root/"cache")
                with patch("qfort.v07.data.CLASS_FILE_COUNT",2):
                    evidence=read_json(root/"cache"/"audit.json")
                    verify_source_accounting(evidence,source)
                    self.assertEqual(evidence["invalid_rows"],1)
                    self.assertEqual(evidence["eligible_rows"],3)
                    self.assertEqual(evidence["invalid_native_counts"]["BenignTraffic"],1)
                    evidence["source_file_rows"]["Benign_Final/shard.pcap.csv"]+=1
                    evidence["source_file_rows"]["DictionaryBruteForce/shard.pcap.csv"]-=1
                    with self.assertRaises(ValueError):
                        verify_source_accounting(evidence,source)
            np.testing.assert_array_equal(np.load(root/"cache"/"histograms.npy"),[[2,1]])

    def test_39_feature_export_and_count_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);paths=[]
            for dirname in ("Benign_Final","DictionaryBruteForce"):
                folder=root/dirname;folder.mkdir()
                p=folder/"test.pcap.csv";paths.append(p)
                # CRLF plus final row without newline.
                p.write_bytes((",".join(CLASS_NATIVE_FEATURES)+"\r\n"+",".join(["1"]*39)+"\r\n"+",".join(["2"]*39)).encode())
                self.assertEqual(physical_csv_rows(p),2)
            validate_headers(paths,CLASS_LAYOUT)
            chunks=list(read_chunks(paths[0],CLASS_VIEWS["rich"],native_label="BenignTraffic"))
            self.assertEqual(chunks[0][0].shape,(2,38))
            counts=class_layout_counts(paths)
            self.assertEqual(counts["total"],4)
            with self.assertRaisesRegex(ValueError,"Source-specific raw counts mismatch"):
                require_class_counts(counts)
            with patch("qfort.v07.data.CLASS_NATIVE_COUNTS",{"BenignTraffic":2,"DictionaryBruteForce":2}), patch("qfort.v07.data.LABEL_MAP",{"BenignTraffic":"benign","DictionaryBruteForce":"bruteforce"}):
                require_class_counts(counts)
            # Missing IAT violates the export schema even though it is excluded from modeling.
            paths[0].write_text(",".join(f for f in CLASS_NATIVE_FEATURES if f!="IAT")+"\n")
            with self.assertRaisesRegex(ValueError,"exact 39-feature"):
                validate_headers(paths,CLASS_LAYOUT)

    def test_both_views_use_same_complete_case_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.pcap.csv"
            a=np.ones((3,39))
            a[1,CLASS_NATIVE_FEATURES.index("IAT")]=np.nan
            a[2,CLASS_NATIVE_FEATURES.index("IGMP")]=np.inf
            pd.DataFrame(a,columns=CLASS_NATIVE_FEATURES).to_csv(p,index=False)
            for view in ("rich","compact"):
                chunks=list(release_chunks(p,CLASS_VIEWS[view],CLASS_LAYOUT,"BenignTraffic"))
                x,y,valid,bad=chunks[0]
                self.assertEqual(len(y),3)
                np.testing.assert_array_equal(valid,[True,False,False])
                self.assertEqual(bad["IAT"],1)
                self.assertEqual(bad["IGMP"],1)
                self.assertTrue(np.isfinite(x[valid]).all())

    def test_count_lock_detects_native_swap_with_same_family_total(self):
        from qfort.v07.data import verify_raw_counts
        native=dict(CLASS_NATIVE_COUNTS)
        native["DoS-UDP_Flood"]+=1
        native["DoS-TCP_Flood"]-=1
        with self.assertRaises(ValueError):
            verify_raw_counts(native,CLASS_FAMILY_COUNTS,CLASS_LAYOUT)

    def test_unknown_label_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"part.csv"
            p.write_text("x,label\n1,unknown\n")
            with self.assertRaises(ValueError): list(read_chunks(p,("x",)))


class AuditTests(unittest.TestCase):
    def test_recompute_and_detect_change(self):
        y=np.array([0,0,1,1]);w=np.ones(4);mixed=np.array([False,True,False,True])
        score=np.array([-.2,.3,.6,.7]);arg=np.array([0,1,1,1]);attack=np.ones(4,dtype=int)
        arrays=dict(test_score=score,calibration_score=score,test_argmax=arg,test_attack_argmax=attack)
        obj=dict(raw=evaluate_views(arg,y,w,w,mixed,2,0,[1],score),operating_points=[])
        for target in (.01,.05):
            t=threshold(score,y,w,0,target)
            v=evaluate_views(np.where(score>t["threshold"],attack,0),y,w,w,mixed,2,0,[1])
            obj["operating_points"].append(dict(calibration=t,test=v,
                operational_gate=True if target==.01 else None,
                prior_precision={str(p):1. for p in PRIORS}))
        check_cell(obj,arrays,(y,w,y,w,w,mixed),2,0,[1])
        obj["raw"]["flow"]["macro_f1"]+=.01
        with self.assertRaises(ValueError):check_cell(obj,arrays,(y,w,y,w,w,mixed),2,0,[1])


try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"requires project PyTorch environment")
class OptimizerTests(unittest.TestCase):
    def test_local_balancing_with_absent_class(self):
        from qfort.v07.optim import local_balanced_weights
        y=torch.tensor([0,0,0,1])
        w=local_balanced_weights(y,3)
        torch.testing.assert_close(w,torch.tensor([2/3,2.,0.]))
        self.assertAlmostEqual(float(w[y].mean()),1.)

    def test_scaffold_option_ii(self):
        from qfort.v07.optim import control_update
        ci=np.array([1.,2.]);c=np.array([.5,.5]);delta=np.array([-.2,.4])
        np.testing.assert_allclose(control_update(ci,c,delta,2,.1),[1.5,-.5])

    def test_sgd_mu_zero_and_scaffold_control_identity(self):
        from qfort.v07.optim import FederatedOptimizer
        from qfort.v02.runner import make_model
        x=torch.randn(20,3,generator=torch.Generator().manual_seed(7))
        y=torch.arange(20)%2
        pools=[np.arange(5*i,5*(i+1)) for i in range(4)]
        models=[make_model(3,2,"mlp",17,torch.device("cpu")) for _ in range(2)]
        opts=[FederatedOptimizer(m,method,4,[5]*4,y,2) for m,method in zip(models,("fedavg_uniform","scaffold"))]
        for opt,m in zip(opts,models):opt.round(m,x,y,pools,x[:4],y[:4],[],"none",17,0,.03)
        for p,q in zip(models[0].parameters(),models[1].parameters()):torch.testing.assert_close(p,q)
        for rnd in range(1,3):
            opts[1].round(models[1],x,y,pools,x[:4],y[:4],[0],"reverse",17,rnd,.03)
            np.testing.assert_allclose(opts[1].c,opts[1].ci.mean(0),atol=1e-10)


if __name__=="__main__":unittest.main()

"""Audit one full Q-FORT replay aggregate archive against the frozen baselines.

Checks aggregate evidence and baseline/execution-code identity; does not have the
private candidate score arrays, trajectories, logs or raw source CSVs. It does
not establish third-party replication or operational eligibility.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
import zipfile

SEEDS = (101, 103, 107, 109, 113)
MODELS = ("mlp", "periodic", "quantum", "quantum_noent")
SCENARIOS = ("non_iid_clean", "concentrated_clean", "concentrated_missing",
             "reverse_missing", "noise_40_missing")
METHODS = ("fedavg", "median", "reference", "qfort", "qfort_adaptive")
EXTRA = ("trimmed_40", "geomedian", "circular_fedavg", "qfort_anchor")
KEYS = ("seed", "scenario", "model", "method")
PRIMARY = ("population_macro_f1", "population_mcc", "population_rare_recall",
           "fpr01_test_fpr", "fpr01_test_tpr", "fpr01_test_rare_recall",
           "fpr05_test_fpr", "fpr05_test_tpr", "fpr05_test_rare_recall")
CORE = {"python":"3.11.9","numpy":"1.26.4","pandas":"2.2.3","sklearn":"1.5.2",
        "torch":"2.5.1+cpu","pennylane":"0.40.0"}
COMMITS = {"v05":"5504349ae794cb09cc22cbc8d21a1f4ff31efa7c",
           "v06":"160dbdf133bc22e835bcfd491d6be6b20d980141"}
CODE = {"launcher_sha256":"447e1198d192280431f50a12d250713fab461aebe236f3d6a4e5a541f29e44b7",
        "comparator_sha256":"d25d2fe6c997c247ad4e71dedc516aed7efe5ba19356000a67d31a34d5cc28f0"}
SPECS = {
    "nf_cic_v2": ("QFORT_v05_nf_cic_v2_20261218_140641_322.zip",
        "733d6924d5057594eeb9fadfa16d37da28b3dd2b058d1035f9e5aec2aca7f87c",
        "16a545a3e139b2e85d08b1b7d9d40328c3689a49d0deaafce6dcf8d7b63e1257", "0.5.0", 1090),
    "nf_ton_v2": ("QFORT_v05_nf_ton_v2_20261218_140641_322.zip",
        "cc7c40cb35c0827ba4fa9393798ed8d24ed63f8337497c402435434c9a5b4642",
        "7751fb955ca50a2c113ec455eddd39ca23fcfa99eb1ab488c4526c43c2a20081", "0.5.0", 1090),
    "nf_bot_v2": ("QFORT_v06_nf_bot_v2_20261219_162241_182.zip",
        "3091a63d64477e6a2569c4b61c2754ffd8a5e51d1063a525fd97e96fbcaaa670",
        "a94465c84ee393609db43464bc48bf84d01d1a68d1fe5b858071bf935d2e7a1b", "0.6.0", 1890),
}
TOLERANCES = {"metric":{"atol":1e-8,"rtol":1e-10},
              "mass":{"atol":1e-5,"rtol":1e-10},
              "score_or_trajectory":{"atol":1e-5,"rtol":1e-6},
              "population_weights":{"atol":1e-8,"rtol":1e-10},
              "scaler":{"atol":1e-8,"rtol":1e-10}}
FILES = ("comparison.json","method_comparison.csv","matched_primary_metrics.csv",
         "discrepancy_examples.csv")
TOP = ("reproduction_verdict.json","pip_freeze.txt","preflight_v05.json","preflight_v06.json")
SECTIONS = {"manifest","source_identity","core_versions","completion","independent_candidate",
            "data_accounting","holdout","holdout_arrays","seed_design","seed_arrays",
            "scenario_design","partition_arrays","tuning_decisions","tuning_tables",
            "checkpoint_decisions","test_records","round_trajectories","saved_predictions",
            "strict_alert_decisions","csv_schema","other_metrics","csv_identity","primary_metrics",
            "operating_decisions","paired_directions","paired_seed_directions"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"),newline="")))


def key(row):
    return (int(row["seed"]), *(row[k] for k in KEYS[1:]))


def index(records):
    d={key(row):row for row in records}
    need(len(d)==len(records),"Duplicate cell")
    return d


def gate(v):
    return v["fpr01_test_fpr"]<=.01+1e-12 and v["fpr01_test_tpr"]>=.8 and v["fpr01_test_rare_recall"]>=.5


def original_metrics(folder, filename, expected):
    candidates=[p for p in folder.glob("*"+filename) if sha(p)==expected]
    need(len(candidates)==1,f"Expected one hash-authenticated original: {filename}")
    with zipfile.ZipFile(candidates[0]) as z:
        members=[n for n in z.namelist() if n.replace("\\","/").split("/")[-1]=="metrics.csv"]
        need(len(members)==1,"Unexpected baseline archive structure")
        return index(rows(z.read(members[0])))


def audit(evidence, originals, code_root):
    supplied=sha(evidence)
    for name, path in (("launcher_sha256","tools/run_independent_reproduction.py"),
                       ("comparator_sha256","tools/compare_independent_runs.py")):
        need(sha(code_root/path)==CODE[name],f"Published code byte fingerprint mismatch: {path}")
    totals=Counter(); summary=[]
    with zipfile.ZipFile(evidence) as z:
        expected=set(TOP)|{f"{name}/{f}" for name in SPECS for f in FILES}
        need(set(z.namelist())==expected and len(z.namelist())==len(expected),"Unexpected ZIP inventory")
        need(z.testzip() is None,"ZIP CRC failure")
        v=json.loads(z.read("reproduction_verdict.json"))
        need(v["status"]=="PASS_NUMERICAL_REPRODUCTION" and v["full_scope"]
             and v["retrained_cells"]==1900 and v["retrained_rounds"]==47500
             and v["publication_eligible"] is False,"Unexpected overall verdict")
        p=v["protocol"]
        need(p["mode"]=="all" and p["planned_datasets"]==list(SPECS) and p["expected_cells"]==1900
             and p["commits"]==COMMITS and all(p[k]==val for k,val in CODE.items())
             and p["publication_eligible"] is False,"Protocol provenance mismatch")
        freeze=dict(line.split("==",1) for line in z.read("pip_freeze.txt").decode().splitlines())
        freeze={k.lower():val for k,val in freeze.items()}
        for package,version in (("numpy","1.26.4"),("pandas","2.2.3"),("scikit-learn","1.5.2"),
                                ("torch","2.5.1+cpu"),("pennylane","0.40.0"),("autoray","0.6.12")):
            need(freeze[package]==version,f"Fresh environment package mismatch: {package}")
        for stage in ("v05","v06"):
            need(json.loads(z.read(f"preflight_{stage}.json"))==
                 {"scientific_evidence":False,"tests_and_smoke":"PASS"},"Preflight failure")
        for name,(filename,archive_hash,csv_hash,version,seal_count) in SPECS.items():
            need(p["input_fingerprints"][name]=={"csv_sha256":csv_hash,"original_archive_sha256":archive_hash},
                 "Input fingerprint mismatch")
            accepted=METHODS+(EXTRA if version=="0.6.0" else ())
            keys=set(product(SEEDS,SCENARIOS,MODELS,accepted))
            baseline=original_metrics(originals,filename,archive_hash)
            data=index(rows(z.read(f"{name}/matched_primary_metrics.csv")))
            need(keys==set(baseline)==set(data),"Incomplete Cartesian matrix")
            r=json.loads(z.read(f"{name}/comparison.json"))
            n=len(keys)
            need(r["dataset"]==name and r["version"]==version and r["cells"]==n and r["rounds"]==25*n
                 and r["baseline_sealed_files"]==r["candidate_sealed_files"]==seal_count
                 and r["original_environment"]==r["retrained_environment"]==CORE
                 and r["tolerances"]==TOLERANCES and r["numeric_status"]=="PASS" and not r["failures"]
                 and r["publication_eligible"] is False,"Comparison header mismatch")
            need(set(r["checks"])==SECTIONS and all(type(c) is int and c>0 for c in r["checks"].values())
                 and r["checks"]["primary_metrics"]==9*n and r["checks"]["checkpoint_decisions"]==n
                 and r["checks"]["operating_decisions"]==3*n
                 and r["max_absolute_differences"]["primary_metrics"]==0.0
                 and all(val==0.0 for val in r["max_absolute_differences"].values())
                 and all(r[k]==0 for k in ("joint_gate_changes","fpr01_compliance_changes","fpr05_compliance_changes")),
                 "Reported numerical comparison mismatch")
            need(not rows(z.read(f"{name}/discrepancy_examples.csv")),"Discrepancy examples exist")
            joint=fpr01=tpr80andfpr=rare50=0
            max_mean_recheck_delta=0.0
            for k in sorted(keys):
                entry=data[k]
                old={f:float(entry[f+"_original"]) for f in PRIMARY}
                new={f:float(entry[f+"_retrained"]) for f in PRIMARY}
                for f in PRIMARY:
                    base=float(baseline[k][f])
                    need(math.isfinite(base) and base==old[f]==new[f]
                         and float(entry[f+"_delta"])==0.0,f"Metric difference: {name} {k} {f}")
                g=gate(old)
                need(g==gate(new) and entry["gate_original"]==entry["gate_retrained"]==str(g),"Gate mismatch")
                joint+=g
                fpr01+=old["fpr01_test_fpr"]<=.01+1e-12
                tpr80andfpr+=old["fpr01_test_fpr"]<=.01+1e-12 and old["fpr01_test_tpr"]>=.8
                rare50+=old["fpr01_test_rare_recall"]>=.5
            # All original and replay metrics agree exactly, so directions cannot change.
            expected_pairs={(a,b,f) for a in ("qfort","qfort_adaptive") for b in accepted if b!=a for f in PRIMARY}
            directions=r["paired_direction_checks"]
            actual_pairs={(d["treatment"],d["control"],d["metric"]) for d in directions}
            need(actual_pairs==expected_pairs and len(directions)==len(expected_pairs)
                 and all(d["changed_cell_directions"]==d["changed_seed_directions"]==0 for d in directions)
                 and r["checks"]["paired_directions"]==100*len(expected_pairs)
                 and r["checks"]["paired_seed_directions"]==5*len(expected_pairs),"Paired contrast mismatch")
            methods=rows(z.read(f"{name}/method_comparison.csv"))
            need(len(methods)==len(accepted) and {x["method"] for x in methods}==set(accepted),"Method summary coverage mismatch")
            for row in methods:
                block=[data[k] for k in sorted(keys) if k[-1]==row["method"]]
                need(int(row["cells"])==len(block)==100 and
                     int(row["joint_original"])==int(row["joint_retrained"])==
                     sum(x["gate_original"]=="True" for x in block),"Method gate/count mismatch")
                for f in PRIMARY:
                    values=[float(x[f+"_original"]) for x in block]
                    mean=sum(values)/len(values)
                    # Python 3.12+ uses a different floating-point summation implementation
                    # than the frozen 3.11.9 runner. Allow only round-off for the newly
                    # recomputed mean; the two exported means must agree exactly.
                    reported=float(row[f+"_original"])
                    max_mean_recheck_delta=max(max_mean_recheck_delta,abs(reported-mean))
                    need(reported==float(row[f+"_retrained"]) and
                         math.isclose(reported,mean,rel_tol=0,abs_tol=1e-14) and
                         float(row[f+"_delta"])==float(row[f+"_max_abs_delta"])==0,"Method mean mismatch")
            expected_v={"dataset":name,"cells":n,"failures":{},"numeric_status":"PASS"}
            need(expected_v in v["datasets"],"Top-level dataset verdict mismatch")
            totals.update(r["checks"])
            summary.append({"dataset":name,"cells":n,"rounds":n*25,"primary_metrics_rechecked":9*n,
                "reported_checks":sum(r["checks"].values()),"reported_failures":0,"max_primary_abs_difference":0.0,
                "max_recomputed_mean_roundoff":max_mean_recheck_delta,"sealed_files_per_run":seal_count,"joint_gate_pass":joint,"fpr01_compliant":fpr01,
                "fpr01_and_tpr80":tpr80andfpr,"rare_recall50":rare50})
        need(len(v["datasets"])==3,"Unexpected verdict datasets")
        return {"status":"PASS_AGGREGATE_EVIDENCE_REVIEW","archive_sha256":supplied,
                "archive_members":len(expected),"dataset_summaries":summary,"total_cells":1900,
                "total_rounds":47500,"total_primary_metrics_rechecked":17100,
                "total_comparator_reported_checks":sum(totals.values()),"comparison_counts":dict(totals),
                "limitation":"Original archive hash and all matched primary metrics were rechecked. The full candidate run, logs and raw CSVs were not supplied; remaining check counts are reported by the local comparator. This is a clean-environment replay, not verified independent operator/hardware replication. No publication eligibility or operational reliability claim."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",required=True,type=Path)
    p.add_argument("--original-dir",required=True,type=Path)
    p.add_argument("--code-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    report=audit(a.evidence,a.original_dir,a.code_root)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2);f.write("\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

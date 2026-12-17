"""Verify Q-FORT v0.3 and its paired v0.2 archive without extracting raw inputs.

Usage: python scripts/verify_v03_archive.py V03.zip V02.zip
The verifier checks stored records, not independent neural-network retraining.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import itertools
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

SEEDS=(17,29,43)
SCENARIOS=("iid_clean","non_iid_clean","concentrated_clean","concentrated_missing",
           "stale_full","stale_missing","reverse_full","reverse_missing")
MODELS=("mlp","periodic","quantum","quantum_noent")
METHODS=("qfort","qfort_no_specialist","qfort_uniform","qfort_no_clip","qfort_no_fallback","qfort_euclidean")
LEGACY={
    "mlp":("fedavg","fedprox","median","trimmed","reference","easa"),
    "periodic":("fedavg","fedprox","median","trimmed","reference","circular","easa","easa_euclidean"),
    "quantum":("fedavg","fedprox","median","trimmed","reference","circular","easa","easa_euclidean"),
    "quantum_noent":("fedavg","easa"),
}
KEYS=["seed","scenario","model","method"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10)


def archive_index(z):
    require(z.testzip() is None,"CRC failure")
    paths={}
    roots=set()
    for info in z.infolist():
        if info.is_dir():
            continue
        path=PurePosixPath(info.filename.replace("\\","/"))
        require(not path.is_absolute() and ".." not in path.parts and len(path.parts)>=2,
                "Unexpected archive member path")
        roots.add(path.parts[0])
        key="/".join(path.parts[1:])
        require(key not in paths,"Duplicate archive member")
        paths[key]=info
    require(len(roots)==1,"Expected one archive root")
    hashes=json.loads(z.read(paths["sha256.json"]))
    require(set(hashes)==set(paths)-{"sha256.json"},"Incomplete hash inventory")
    for p,h in hashes.items():
        require(hashlib.sha256(z.read(paths[p])).hexdigest()==h,f"Checksum failure: {p}")
    return paths


def verify_metrics(record,audit,population=False):
    matrix=np.asarray(record["confusion"],dtype=np.int64)
    classes=audit["classes"]; rare=audit["rare_targets"]
    require(matrix.shape==(len(classes),len(classes)) and (matrix>=0).all(),"Bad confusion")
    a=matrix.astype(np.float64)
    tp,support,predicted=np.diag(a),a.sum(1),a.sum(0)
    expected=audit["support"]["test"]["population_rows" if population else "sample_rows"]
    require(np.array_equal(support,expected) and np.array_equal(support,record["class_support"]),
            "Test support mismatch")
    recall=tp/support; f1=2*tp/(support+predicted)
    n=support.sum()
    den=math.sqrt(max(0.,(n*n-predicted@predicted)*(n*n-support@support)))
    mcc=(n*tp.sum()-support@predicted)/den if den else 0.
    require(np.allclose(recall,record["per_class_recall"]) and
            close(recall.mean(),record["balanced_accuracy"]) and close(f1.mean(),record["macro_f1"]) and
            close(mcc,record["mcc"]) and close(recall[rare].mean(),record["rare_recall"]),
            "Confusion-derived metrics disagree")
    if population:
        benign=classes.index("benign"); attack=np.arange(len(classes))!=benign
        require(close(1-recall[benign],record["binary_fpr"]) and
                close(1-a[attack,benign].sum()/support[attack].sum(),record["binary_tpr"]),
                "Binary FPR/TPR mismatch")
        require(record["population_rows"]==sum(expected) and
                record["groups"]==sum(audit["support"]["test"]["population_groups"]),
                "Population counts mismatch")


def check_csv(row,result):
    for k,v in result.items():
        if k not in row:
            raise ValueError(f"Missing CSV field {k}")
        x=row[k]
        if isinstance(v,list):
            require(ast.literal_eval(x)==v,f"CSV list mismatch {k}")
        elif isinstance(v,(int,float)):
            require(close(x,v),f"CSV numeric mismatch {k}")
        elif v is None:
            require(pd.isna(x),f"CSV null mismatch {k}")
        else:
            require(x==v,f"CSV value mismatch {k}")


def verify(v03,v02):
    with ZipFile(v03) as z, ZipFile(v02) as old:
        f=archive_index(z); g=archive_index(old)
        read=lambda p:z.read(f[p]); prev=lambda p:old.read(g[p])
        load=lambda p:json.loads(read(p)); load_old=lambda p:json.loads(prev(p))
        manifest=load("manifest.json"); earlier=load_old("manifest.json")
        require(manifest["version"]=="0.3.0" and earlier["version"]=="0.2.0","Wrong version")
        require(manifest["profile"]==earlier["profile"]=="development" and
                manifest["publication_eligible"] is False and earlier["publication_eligible"] is False,
                "Expected development-only profiles")
        require(manifest["configuration"]==earlier["configuration"] and
                manifest["source"]==earlier["source"] and
                manifest["baseline"]["commit"]==earlier["commit"],"Provenance drift")
        require(load("data_audit.json")==load_old("data_audit.json"),"Raw data audit differs")
        require(manifest["configuration"]["seeds"]==list(SEEDS) and
                manifest["configuration"]["rounds"]==25 and manifest["configuration"]["clients"]==10,
                "Unexpected experimental configuration")
        require(load("completion.json")==dict(new_runs=552,comparison_runs=576,
                comparison_origin="v02_reused",publication_eligible=False),"Completion mismatch")
        frame=pd.read_csv(io.BytesIO(read("metrics.csv")),float_precision="round_trip")
        require(not frame.duplicated(KEYS).any() and len(frame)==1128,"Invalid metrics matrix")
        rows=frame.set_index(KEYS).to_dict(orient="index")
        new_keys={(s,c,m,a) for s,c,m in itertools.product(SEEDS,SCENARIOS,MODELS)
                  for a in METHODS if not (m=="mlp" and a=="qfort_euclidean")}
        old_keys={(s,c,m,a) for s,c,m in itertools.product(SEEDS,SCENARIOS,MODELS) for a in LEGACY[m]}
        require(set(rows)==new_keys|old_keys,"Unexpected run identities")
        require(set(p for p in f if p.endswith(".json") and p.count("/")==2 and
                    not p.endswith("/design.json"))==
                {f"seed_{s}/{c}/{m}_{a}.json" for s,c,m,a in new_keys},"Unexpected result files")
        audited={}
        for seed in SEEDS:
            p=f"seed_{seed}/audit.json"
            audit=load(p); audited[seed]=audit
            require(audit==load_old(p),"Split audit differs")
            with np.load(io.BytesIO(read(f"seed_{seed}/groups.npz")),allow_pickle=False) as x, \
                 np.load(io.BytesIO(prev(f"seed_{seed}/groups.npz")),allow_pickle=False) as y:
                require(set(x.files)==set(y.files),"Split names differ")
                for k in x.files:
                    require(np.array_equal(x[k],y[k]),"Group sequences differ")
                    require(hashlib.sha256(x[k].astype("<i8").tobytes()).hexdigest()==
                            audit["selected_group_sequence_sha256"][k],"Group hash mismatch")
                for a,b in itertools.combinations(x.files,2):
                    require(not np.intersect1d(x[a],x[b]).size,"Split overlap")
            for scenario in SCENARIOS:
                p=f"seed_{seed}/{scenario}/design.json"
                require(load(p)==load_old(p),"Matched scenario design differs")
                p=f"seed_{seed}/{scenario}/partition.npz"
                with np.load(io.BytesIO(read(p)),allow_pickle=False) as x, np.load(io.BytesIO(prev(p)),allow_pickle=False) as y:
                    require(set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x.files),
                            "Reference or client partition mismatch")
        for key in old_keys:
            s,c,m,a=key
            result=load_old(f"seed_{s}/{c}/{m}_{a}.json")["result"]
            payload=dict(result,origin="v02_reused")
            check_csv(dict(rows[key],seed=s,scenario=c,model=m,method=a),payload)
            verify_metrics(result,audited[s])
        bounds=0; fallback=0; zero=0
        for key in new_keys:
            s,c,m,a=key
            d=load(f"seed_{s}/{c}/{m}_{a}.json")
            result,trace,pop=d["result"],d["trajectory"],d["population_test"]
            require((result["seed"],result["scenario"],result["model"],result["method"])==key,
                    "Result identity mismatch")
            check_csv(dict(rows[key],seed=s,scenario=c,model=m,method=a),result)
            verify_metrics(result,audited[s]);verify_metrics(pop,audited[s],True)
            for field in ("macro_f1","mcc","rare_recall"):
                require(close(result["population_"+field],pop[field]),"Population result mismatch")
            require(close(result["population_fpr"],pop["binary_fpr"]) and
                    close(result["population_tpr"],pop["binary_tpr"]),"Population binary result mismatch")
            require([t["round"] for t in trace]==list(range(1,26)),"Incomplete trajectory")
            best=max(trace,key=lambda t:t["validation_macro_f1"])
            require(best["round"]==result["selected_round"] and
                    close(best["validation_macro_f1"],result["validation_macro_f1"]) and
                    close(best["validation_rare_recall"],result["validation_rare_recall"]),
                    "Validation selection mismatch")
            for t in trace:
                w=np.asarray(t["weights"]); scales=np.asarray(t["clip_scales"])
                norms=np.asarray(t["raw_norms"]); terms=np.asarray(t["contribution_norms"])
                require(all(v.shape==(10,) and np.isfinite(v).all() for v in (w,scales,norms,terms)),
                        "Invalid per-client arrays")
                require(close(w.sum(),1) and w.min()>=.025-1e-10 and w.max()<=.2+1e-10,
                        "Weight floor/cap violation")
                require(np.allclose(terms,w*norms*scales) and close(w.max(),t["max_weight"]) and
                        close(w.min(),t["min_weight"]) and close(1/(w@w),t["effective_clients"]),
                        "Stored contribution/weight mismatch")
                radius=t["radius"]
                expected=np.clip(2*np.median(norms[norms>0]) if (norms>0).any() else 0,.05,2.)
                require(close(radius,expected),"Radius rule mismatch")
                require(t["clipped"]==(a!="qfort_no_clip"),"Clipping flag mismatch")
                if t["clipped"]:
                    bounds+=1
                    require(np.allclose(scales,np.minimum(1,radius/np.maximum(norms,1e-30))) and
                            close(t["max_direct_bound"],.2*radius) and terms.max()<=.2*radius+1e-10 and
                            t["step_norm"]<=radius+1e-10,"Direct bound violation")
                else:
                    require(np.allclose(scales,1) and t["max_direct_bound"] is None,"No-clip mismatch")
                require(t["zero_step"]==(t["step_norm"]<=1e-12),"Zero-step mismatch")
                fallback+=t["fallback"];zero+=t["zero_step"]
            require(close(result["fallback_rate"],np.mean([t["fallback"] for t in trace])) and
                    close(result["zero_step_rate"],np.mean([t["zero_step"] for t in trace])),
                    "Run fallback/liveness summary mismatch")
        summary=pd.read_csv(io.BytesIO(read("summary.csv")))
        calculated=frame.groupby(["model","method","origin"],sort=True).agg(
            runs=("macro_f1","size"),mean_macro_f1=("macro_f1","mean"),mean_mcc=("mcc","mean"),
            mean_rare_recall=("rare_recall","mean"),mean_seconds=("seconds","mean")).reset_index()
        pd.testing.assert_frame_equal(summary,calculated,check_exact=False,rtol=1e-9,atol=1e-10)
        paired=pd.read_csv(io.BytesIO(read("paired_fedavg.csv")))
        require(len(paired)==552 and not paired.duplicated(KEYS).any(),"Paired table count mismatch")
        for r in paired.to_dict("records"):
            key=tuple(r[k] for k in KEYS); base=key[:3]+("fedavg",)
            for field in ("macro_f1","mcc","rare_recall"):
                require(close(r["delta_"+field],rows[key][field]-rows[base][field]),"Paired delta mismatch")
        seed_summary=pd.read_csv(io.BytesIO(read("paired_seed_summary.csv")))
        delta_fields=["delta_macro_f1","delta_mcc","delta_rare_recall"]
        calculated=paired.groupby(["seed","model","method"],sort=True)[delta_fields].mean().reset_index()
        pd.testing.assert_frame_equal(seed_summary,calculated,check_exact=False,rtol=1e-9,atol=1e-10)
        diagnostics=pd.read_csv(io.BytesIO(read("diagnostic_summary.csv")))
        groups=["model","method","scenario"]
        fields=[c for c in diagnostics.columns if c not in groups]
        calculated=frame[frame.origin=="v03_new"].groupby(groups,sort=True)[fields].mean().reset_index()
        pd.testing.assert_frame_equal(diagnostics,calculated,check_exact=False,rtol=1e-9,atol=1e-10)
        return dict(status="PASS",archive=v03.name,sha256=hashlib.sha256(v03.read_bytes()).hexdigest(),
                    baseline_archive=v02.name,baseline_sha256=hashlib.sha256(v02.read_bytes()).hexdigest(),
                    commit=manifest["commit"],files=len(f),checksums_verified=len(f)-1,
                    new_runs=len(new_keys),reused_runs=len(old_keys),new_rounds=len(new_keys)*25,
                    clipped_rounds_checked=bounds,zero_steps=zero,fallback_rounds=fallback,
                    matched_group_splits=3,matched_scenario_partitions=24,publication_eligible=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("v03",type=Path);p.add_argument("v02",type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.v03,args.v02),indent=2))


if __name__=="__main__":
    main()

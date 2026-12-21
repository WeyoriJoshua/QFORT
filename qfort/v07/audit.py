"""Recompute score-based metrics, verify the locked matrix, export aggregate evidence."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

from qfort.v02.io import read_json, write_json, digest, seal, verify
from qfort.v05.evaluation import evaluate_views, threshold
from .protocol import (PROFILE, SMOKE, MODELS, METHODS, COMPACT_MODELS, COMPACT_METHODS,
                       SCENARIOS, GATE, PRIORS, FAMILY_COUNTS)


def expected_keys(manifest):
    keys=set()
    for view in manifest["views"]:
        for seed in manifest["profile"]["seeds"]:
            models=manifest["models"][view];methods=manifest["methods"][view]
            for kind in models:
                keys.add((view,seed,"pooled",kind,"central_sgd"))
                for scenario in SCENARIOS:
                    keys.update((view,seed,scenario,kind,method) for method in methods)
                    if scenario in {"non_iid_clean","concentrated_clean"}:
                        keys.add((view,seed,scenario,kind,"local_ensemble"))
            keys.add((view,seed,"pooled","hgb","central_hgb"))
    return keys


def equal(a,b,path=""):
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):
            raise ValueError(f"Metric keys differ at {path}")
        for k in a: equal(a[k],b[k],f"{path}/{k}")
    elif isinstance(a,list):
        if len(a)!=len(b): raise ValueError(f"Metric length differs at {path}")
        for i,(x,y) in enumerate(zip(a,b)): equal(x,y,f"{path}/{i}")
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        if not isinstance(b,(float,int,np.number)) or not np.isclose(a,b,atol=1e-9,rtol=1e-10):
            raise ValueError(f"Numeric metric mismatch at {path}: {a} vs {b}")
    elif a!=b:
        raise ValueError(f"Metric mismatch at {path}")


def check_cell(obj,arrays,holdout,classes,benign,rare):
    score=arrays["test_score"];cal=arrays["calibration_score"]
    arg=arrays["test_argmax"];attack=arrays["test_attack_argmax"]
    yc,wc,yt,wt,gw,mixed=holdout
    if (not np.isfinite(score).all() or not np.isfinite(cal).all() or
        not np.isin(attack,np.delete(np.arange(classes),benign)).all()):
        raise ValueError("Invalid held-out scores or attack class")
    equal(obj["raw"],evaluate_views(arg,yt,wt,gw,mixed,classes,benign,rare,score))
    for i,target in enumerate((.01,.05)):
        expected=threshold(cal,yc,wc,benign,target)
        item=obj["operating_points"][i]
        equal(item["calibration"],expected)
        pred=np.where(score>expected["threshold"],attack,benign)
        v=evaluate_views(pred,yt,wt,gw,mixed,classes,benign,rare)
        equal(item["test"],v)
        flow=v["flow"];fpr,tpr,rr=flow["fpr"],flow["tpr"],flow["rare_recall"]
        gate=bool(fpr<=GATE["fpr"] and tpr>=GATE["tpr"] and rr>=GATE["rare_recall"]) if i==0 else None
        equal(item["operational_gate"],gate)
        for prior in PRIORS:
            den=prior*tpr+(1-prior)*fpr
            equal(item["prior_precision"][str(prior)],prior*tpr/den if den else None)


def audit(run):
    run=Path(run);verify(run)
    manifest=read_json(run/"manifest.json")
    synthetic=manifest["synthetic"]
    if not synthetic:
        if (manifest["profile"]!=PROFILE or manifest["views"]!=["rich","compact"] or
            manifest["models"]!={"rich":list(MODELS),"compact":list(COMPACT_MODELS)} or
            manifest["methods"]!={"rich":list(METHODS),"compact":list(COMPACT_METHODS)}):
            raise ValueError("Protocol mismatch")
    elif manifest["profile"]!=SMOKE:
        raise ValueError("Smoke profile mismatch")
    keys=set();audits={};metadata=[]
    for view in manifest["views"]:
        base=run/view;data=read_json(base/"data_audit.json")
        if not synthetic:
            from .data import verify_source_accounting, layout_views, schema_id
            source=manifest["source"]
            expected={k:list(v) for k,v in layout_views(source["layout"]).items()}
            if manifest["feature_schemas"] != expected or source["feature_schemas"] != expected or source["schema_id"]!=schema_id(source["layout"]) or data["features"] != expected[view]:
                raise ValueError("Feature-export schema mismatch")
            verify_source_accounting(data,source)
            if audits:
                previous=next(iter(audits.values()))["data"]
                for field in ("source_file_rows","source_native_counts","source_family_counts","source_sha256",
                              "invalid_rows","invalid_file_rows","invalid_native_counts",
                              "eligible_native_counts","eligible_family_counts","eligible_rows"):
                    equal(data[field],previous[field],field)
                if source["layout"]=="class_directory_pcap_csv":
                    equal(data["invalid_feature_cells"],previous["invalid_feature_cells"],"invalid_feature_cells")
        classes=sorted(data["class_rows"]);benign=classes.index("benign")
        with np.load(base/"holdout.npz",allow_pickle=False) as z:
            holdout=(z["calibration"][:,1],z["calibration_weights"],z["test"][:,1],z["test_weights"],
                     z["group_weights"],z["mixed"])
            roles=[z[f"split_{k}"] for k in ("train","validation","reference","calibration","test")]
            if not np.isin(z["calibration"][:,0],roles[3]).all() or not np.isin(z["test"][:,0],roles[4]).all():
                raise ValueError("Selected holdout escaped parent role")
            concat=np.concatenate(roles)
            if len(np.unique(concat))!=len(concat):
                raise ValueError("Split overlap")
        audits[view]=dict(data=data,holdout=read_json(base/"holdout_audit.json"))
        for folder in sorted(base.glob("seed_*")):
            seed_audit=read_json(folder/"audit.json");rare=seed_audit["rare_targets"]
            metadata.append(dict(view=view,**seed_audit))
            with np.load(folder/"groups.npz",allow_pickle=False) as g:
                train=g["train"];val=g["validation"]
            if not np.isin(train[:,0],roles[0]).all() or not np.isin(val[:,0],roles[1]).all():
                raise ValueError("Selected train/validation escaped parent role")
            for scenario in SCENARIOS:
                with np.load(folder/scenario/"partition.npz",allow_pickle=False) as z:
                    ref=z["reference"]
                    clients=[z[f"client_{i}"] for i in range(manifest["profile"]["clients"])]
                if not np.isin(ref[:,0],roles[2]).all():
                    raise ValueError("Reference escaped parent role")
                if not np.array_equal(np.sort(np.concatenate(clients)),np.arange(len(train))):
                    raise ValueError("Incomplete/disjoint client assignment")
                groups=[np.unique(train[c,0]) for c in clients]
                if len(np.unique(np.concatenate(groups)))!=sum(map(len,groups)):
                    raise ValueError("Feature group split across clients")
            for file in sorted(folder.rglob("*.json")):
                obj=read_json(file)
                if "key" not in obj: continue
                key=tuple(obj["key"])
                if key in keys or key[0]!=view or key[1]!=seed_audit["seed"]:
                    raise ValueError("Invalid or duplicate cell")
                keys.add(key)
                pred=file.with_name(file.stem+"_predictions.npz")
                if digest(pred)!=obj["prediction_sha256"]:
                    raise ValueError("Prediction hash mismatch")
                with np.load(pred,allow_pickle=False) as arrays:
                    check_cell(obj,arrays,holdout,len(classes),benign,rare)
                if key[4] in METHODS:
                    if len(obj["trajectory"])!=manifest["profile"]["rounds"]:
                        raise ValueError("Missing rounds")
    if keys != expected_keys(manifest):
        raise ValueError("Missing or extra locked cells")
    # Rebuild CSV from sealed cell JSON files rather than trust the old summary.
    from .runner import metric_row
    rows=[]
    for view in manifest["views"]:
        for file in (run/view).rglob("*.json"):
            obj=read_json(file)
            if "key" in obj: rows.append(metric_row(obj))
    frame=pd.DataFrame(rows)
    cols=["view","seed","scenario","model","method"]
    recorded=pd.read_csv(run/"metrics.csv")
    pd.testing.assert_frame_equal(frame.sort_values(cols).reset_index(drop=True).reindex(columns=recorded.columns),
        recorded.sort_values(cols).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-9)
    return frame,dict(cells=len(keys),recomputed_cells=len(keys),synthetic=synthetic,
        publication_eligible=False,source_audits=audits,seed_audits=metadata,
        matrix_counts={v:int((frame.view==v).sum()) for v in manifest["views"]})


def publish(run,out):
    run=Path(run);out=Path(out)
    frame,report=audit(run)
    if report["synthetic"]:
        raise ValueError("Synthetic campaign cannot be published as external evidence")
    if out.exists(): raise ValueError("Publication output already exists")
    out.mkdir(parents=True)
    # Never export group IDs, features, per-record scores, source paths or models.
    for name in ("manifest.json","completion.json","metrics.csv","quantum_parity.json"):
        shutil.copy2(run/name,out/name)
    # Remove scaler moments and per-seed fingerprints from aggregate export.
    for seed in report["seed_audits"]:
        for name in ("scaler_mean","scaler_scale","selected_train","selected_validation","selected_reference"):
            seed.pop(name,None)
    write_json(out/"audit.json",report)
    fields=["flow_macro_f1","group_macro_f1","flow_mcc","flow_rare_recall","fpr01","tpr01",
            "rare01","precision01","gate01","seconds","model_control_bytes"]
    frame.groupby(["view","model","scenario","method"])[fields].mean().reset_index().to_csv(out/"summary.csv",index=False)
    fed=frame[frame.method.isin(METHODS)]
    index=["view","seed","scenario","model"]
    pairs=[]
    for method in METHODS:
        if method=="qfort_adaptive": continue
        matched=fed[fed.method=="qfort_adaptive"].merge(fed[fed.method==method],on=index,
                        suffixes=("_qfort","_control"),validate="one_to_one")
        matched["comparator"]=method
        for field in fields:
            matched["delta_"+field]=matched[field+"_qfort"].astype(float)-matched[field+"_control"].astype(float)
        pairs.append(matched[index+["comparator"]+["delta_"+x for x in fields]])
    paired=pd.concat(pairs,ignore_index=True)
    paired.to_csv(out/"paired_cells.csv",index=False)
    paired.groupby(["view","seed","model","comparator"])[["delta_"+x for x in fields]].mean().reset_index().to_csv(
        out/"paired_seed_summary.csv",index=False)
    seal(out);verify(out)
    archive=out.parent/(out.name+".zip")
    if archive.exists():raise ValueError("Archive exists")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(out.iterdir()):
            z.write(file,file.name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None: raise ValueError("Archive CRC error")
    archive.with_suffix(".zip.sha256").write_text(f"{digest(archive)}  {archive.name}\n")
    print("Aggregate evidence:",archive.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path);p.add_argument("--publish",type=Path)
    a=p.parse_args()
    if a.publish:publish(a.run,a.publish)
    else:
        _,report=audit(a.run);print("AUDIT PASS:",report["cells"],"cells")
if __name__=="__main__":main()

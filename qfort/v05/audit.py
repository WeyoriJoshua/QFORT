"""Post-run consistency gate: reconstruct calibration and detection from scores.

Checks are not a retraining reproduction and do not authenticate original CSVs.
Only aggregated audit details may be published.
"""
import argparse
import itertools
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from qfort.v02.io import digest,read_json,verify
from .aggregation import METHODS,MAX_BLEND,capped_probability
from .data import SPLITS,SCENARIOS,fingerprint
from .evaluation import evaluate,evaluate_views,ratio_se,threshold,TARGETS

MODELS=("mlp","periodic","quantum","quantum_noent")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def close(a,b,msg):
    if a is None or b is None:
        require(a is None and b is None,msg)
    elif isinstance(a,(int,float,np.number)):
        require(math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-7),msg)
    elif isinstance(a,str):
        require(a==b,msg)
    elif isinstance(a,list):
        require(len(a)==len(b),msg)
        for i,j in zip(a,b):
            close(i,j,msg)
    elif isinstance(a,dict):
        for k,v in a.items():
            require(k in b,msg+" missing "+k);close(v,b[k],msg+" "+k)
    else:
        require(a==b,msg)


def npz(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def audit_run(root, *, version="0.5.0", methods=METHODS, extra_round_check=None):
    root=Path(root);verify(root)
    m=read_json(root/"manifest.json");c=read_json(root/"completion.json")
    require(m["version"]==version and not c["publication_eligible"],"Version/publication flag")
    seeds=m["configuration"]["seeds"];nclients=m["configuration"]["clients"];rounds=m["configuration"]["rounds"]
    expected=set(itertools.product(seeds,SCENARIOS,MODELS,methods))
    require(c["runs"]==m["expected_runs"]==len(expected) and c["rounds"]==len(expected)*rounds,"Completion counts")
    data=read_json(root/"data_audit.json");hold=read_json(root/"holdout_audit.json")
    classes=sorted(data["class_rows"]);k=len(classes);benign=classes.index("benign")
    full=npz(root/"holdout_memberships.npz");allids=np.concatenate([full[s] for s in SPLITS])
    require(np.array_equal(np.sort(allids),np.arange(data["groups"])),"Outer split overlap/omission")
    rows=np.zeros(k,dtype=np.int64)
    for s in SPLITS:
        require(fingerprint(full[s])==hold["splits"][s]["sha256"],"Split fingerprints")
        rows+=np.array([hold["splits"][s]["class_rows"][cl] for cl in classes],dtype=np.int64)
    require(np.array_equal(rows,[data["class_rows"][cl] for cl in classes]),"Original class mass")
    def sample(s,select,weights,ak):
        pair=full[select];w=full[weights]
        require(np.isin(pair[:,0],full[s]).all() and len(np.unique(pair,axis=0))==len(pair),"Population sample")
        require(fingerprint(pair)==hold[ak]["selected_sha256"],"Sample fingerprint")
        require(np.allclose(np.bincount(pair[:,1],weights=w,minlength=k),
                            [hold["splits"][s]["class_rows"][cl] for cl in classes]),"Poststratified mass")
        return pair[:,1],w
    yc,wc=sample("calibration","calibration_selected","calibration_weights","calibration")
    yt,wt=sample("test","test_selected","test_weights","population_test")
    require(np.isin(full["capped_test"][:,0],full["test"]).all() and
            fingerprint(full["capped_test"])==hold["capped_test_sha256"],"Capped test")
    frame=pd.read_csv(root/"metrics.csv")
    keys=["seed","scenario","model","method"]
    require(len(frame)==len(expected) and set(map(tuple,frame[keys].to_numpy()))==expected,"Matrix")
    frame=frame.set_index(keys)
    count=0;bounded=0;predictions=0;thresholds=0;partitions=0
    for seed in seeds:
        folder=root/f"seed_{seed}";a=read_json(folder/"audit.json");g=npz(folder/"groups.npz");rare=a["rare_targets"]
        for split in ("train","validation"):
            require(np.isin(g[split][:,0],full[split]).all() and fingerprint(g[split])==a["selected_"+split],
                    "Seed sample membership")
        for s in SCENARIOS:
            cell=folder/s;design=read_json(cell/"design.json");part=npz(cell/"partition.npz")
            ref=part["reference"];require(np.isin(ref[:,0],full["reference"]).all() and len(np.unique(ref,axis=0))==len(ref),"Reference pairs")
            require(len(ref)==design["reference_pairs"],"Reference budget")
            require(len(ref)==a["reference_budget_pairs"],"Reference equality")
            if "missing" in s:require(not np.any(ref[:,1]==a["concentrated_target"]),"Missing evidence")
            pools=[part[f"client_{i}"] for i in range(nclients)]
            require(np.array_equal(np.sort(np.concatenate(pools)),np.arange(len(g["train"]))),"Client allocation")
            unique=[np.unique(g["train"][p,0]) for p in pools]
            require(len(np.unique(np.concatenate(unique)))==sum(len(x) for x in unique),"Group split across clients")
            partitions+=1
        for model in MODELS:
            tune=read_json(folder/f"tuning_{model}.json")
            close(tune["selected"]["validation"]["selection_utility"],
                  max(x["validation"]["selection_utility"] for x in tune["trials"]),"Tune selection")
        for _,s,model,method in sorted(x for x in expected if x[0]==seed):
            cell=folder/s;obj=read_json(cell/f"{model}_{method}.json");p=cell/f"{model}_{method}_predictions.npz"
            r=obj["result"];row=frame.loc[(seed,s,model,method)]
            require(tuple(r[v] for v in keys)==(seed,s,model,method),"Result key")
            for col in row.index:
                value=None if pd.isna(row[col]) else row[col]
                close(r[col],value,"Metric CSV "+col)
            require(digest(p)==obj["prediction_sha256"],"Prediction digest");z=npz(p)
            require(len(z["calibration_score"])==len(yc) and len(z["test_score"])==len(yt) and
                    len(z["test_argmax"])==len(yt) and len(z["test_attack_argmax"])==len(yt),"Prediction shape")
            require(np.isfinite(z["calibration_score"]).all() and np.isfinite(z["test_score"]).all() and
                    not np.any(z["test_attack_argmax"]==benign),"Prediction validity")
            design=read_json(cell/"design.json")
            client_counts=np.asarray(design["client_counts"]).sum(1)
            ref_n=np.asarray(design["reference_support"])
            quality=float(np.mean(np.where(ref_n>=3,ref_n/(ref_n+10.),0.)))
            tr=obj["trajectory"];require(len(tr)==rounds and [v["round"] for v in tr]==list(range(1,rounds+1)),"Round trajectory")
            require(int(np.argmax([v["selection_utility"] for v in tr]))+1==r["selected_round"],"Round selection")
            close(r["validation_utility"],tr[r["selected_round"]-1]["selection_utility"],"Validation utility")
            close(r["fallback_rate"],np.mean([v["fallback"] for v in tr]),"Fallback rate")
            close(r["zero_step_rate"],np.mean([v["zero_step"] for v in tr]),"Zero-step rate")
            for v in tr:
                count+=1
                if extra_round_check is not None:
                    extra_round_check(method,v,client_counts)
                if not method.startswith("qfort"):continue
                bounded+=1;w=np.asarray(v["weights"]);norm=np.asarray(v["raw_norms"]);cl=np.asarray(v["clip_scales"])
                cap=min(1.,2/nclients);radius=float(np.clip(2*np.median(norm),.05,2))
                require(np.all(w>=0) and np.all(w<=cap+1e-10) and np.isclose(w.sum(),1),"Weight bound")
                close(v["radius"],radius,"Tangent radius");close(cl.tolist(),np.minimum(1,radius/np.maximum(norm,1e-30)).tolist(),"Clipping")
                close(v["contribution_norms"],(w*norm*cl).tolist(),"Contribution magnitude")
                require(max(v["contribution_norms"])<=cap*radius+1e-10 and v["step_norm"]<=radius+1e-10,"Direct bound")
                if method=="qfort_adaptive":
                    anchor=np.asarray(v["anchor_weights"]);lam=v["blend"]
                    require(0<=lam<=MAX_BLEND and np.all(w>=(1-lam)*anchor-1e-10) and
                            np.isclose(anchor.sum(),1) and np.all(anchor<=cap+1e-10),"Anchor mass bound")
                    close(anchor.tolist(),capped_probability(client_counts,cap).tolist(),"Capped sample anchor")
                    close(v["reference_reliability"],quality,"Reference reliability")
                    close(lam,0. if v["fallback"] else MAX_BLEND*quality**2,"Adaptive blend")
                    close(v["min_anchor_ratio"],float(np.min(w/anchor)),"Relative anchor mass")
                    if v["fallback"]:require(lam==0 and np.allclose(w,anchor),"Anchor fallback")
            group_w=full["test_group_weights"];amb=full["test_ambiguous"]
            raw=evaluate_views(z["test_argmax"],yt,wt,group_w,amb,k,benign,rare,z["test_score"])
            raw["flow"]["partial_auc_05"]=float(roc_auc_score(yt!=benign,z["test_score"],sample_weight=wt,max_fpr=.05))
            raw["design_uncertainty"]=ratio_se(z["test_argmax"]!=benign,yt,wt,full["test_counts"],full["test_pi"],k,benign)
            close(raw,obj["population_argmax"],"Uncalibrated score reconstruction")
            for metric in ("macro_f1","mcc","rare_recall","fpr","tpr","precision"):
                close(r["population_"+metric],raw["flow"][metric],"Population summary "+metric)
            close(r["population_ap"],raw["flow"]["average_precision"],"AP")
            close(r["population_auc"],raw["flow"]["roc_auc"],"AUC")
            close(r["population_partial_auc"],raw["flow"]["partial_auc_05"],"Partial AUC")
            close(r["group_macro_f1"],raw["group_balanced"]["macro_f1"],"Group summary")
            cap=evaluate(z["capped_argmax"],full["capped_test"][:,1],np.ones(len(full["capped_test"])),k,benign,rare)
            for metric in ("macro_f1","mcc","rare_recall","confusion","class_support","per_class_recall"):
                close(cap[metric],obj["capped_test"][metric],"Capped "+metric)
                if metric in ("macro_f1","mcc","rare_recall"):
                    close(r[metric],cap[metric],"Capped summary "+metric)
            for j,target in enumerate(TARGETS):
                t=threshold(z["calibration_score"],yc,wc,benign,target)
                t.update(ratio_se(z["calibration_score"]>t["threshold"],yc,wc,full["calibration_counts"],full["calibration_pi"],k,benign))
                pred=np.where(z["test_score"]>t["threshold"],z["test_attack_argmax"],benign)
                test=evaluate_views(pred,yt,wt,group_w,amb,k,benign,rare)
                test["design_uncertainty"]=ratio_se(pred!=benign,yt,wt,full["test_counts"],full["test_pi"],k,benign)
                close(t,obj["calibrated_test"][j]["calibration"],"Threshold reconstruction")
                close(test,obj["calibrated_test"][j]["test"],"Calibrated score reconstruction")
                tag="fpr01" if target==.01 else "fpr05"
                close(r[tag+"_calibration_fpr"],t["calibration_fpr"],"Calibration summary")
                for field in ("fpr","tpr","precision","rare_recall","macro_f1","false_alerts"):
                    close(r[tag+"_test_"+field],test["flow"][field],"Calibrated summary "+field)
                thresholds+=1
            predictions+=1
    require(count==c["rounds"] and predictions==c["runs"],"Audit completeness")
    return dict(status="PASS archived score and membership consistency; no retraining reproduction",
                runs=predictions,rounds=count,bounded_rounds=bounded,partitions=partitions,
                reconstructed_thresholds=thresholds,verified_files=len(read_json(root/"sha256.json")),
                publication_eligible=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True)
    a=p.parse_args();print(audit_run(a.run))


if __name__=="__main__":
    main()

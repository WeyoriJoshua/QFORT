"""Matched conflict-inclusive Q-FORT v0.5 campaign (500 runs per corpus)."""
import argparse
from dataclasses import asdict
from importlib.metadata import version as package_version
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

from qfort.run import snapshot,commit
from qfort.v02.runner import (run_git,make_model,predict,metrics,fit,class_weights,atomic_npz)
from qfort.v02.model import parity_report
from qfort.v02.io import digest,read_json,seal,verify,write_json
from qfort.v03.runner import flatten,rebuild
from qfort.v04.runner import reference_scores,shifted,perturb
from . import VERSION
from .aggregation import aggregate,Config,MAX_BLEND,METHODS
from .data import (EXTERNAL,PROFILE,SMOKE,SCENARIOS,HOLDOUT_SEED,outer_split,seed_design,
                   class_pairs,population_sample,load_store,synthetic_store,fingerprint,histogram_audit)
from .evaluation import scores,threshold,evaluate_views,ratio_se,TARGETS

MODELS=("mlp","periodic","quantum","quantum_noent")


def expected_count(profile, methods=METHODS):
    return len(profile["seeds"])*len(MODELS)*len(methods)*len(SCENARIOS)


def tensors(store,pairs,scaler):
    return (torch.from_numpy(scaler.transform(store.x[pairs[:,0]]).astype(np.float32)),
            torch.from_numpy(pairs[:,1].astype(np.int64)))


def validation_score(logits,y,rare,classes,benign):
    v=metrics(logits,y,rare,classes)
    score,_,_=scores(logits.numpy(),benign)
    binary=y.numpy()!=benign
    pauc=float(roc_auc_score(binary,score,max_fpr=.05))
    v["low_fpr_partial_auc"]=pauc
    v["selection_utility"]=.5*v["macro_f1"]+.5*pauc
    return v


def tune(kind,x,y,xv,yv,rare,classes,benign,seed,profile):
    trials=[]
    for lr in (.003,.01):
        for objective in ("standard","sqrt_inverse"):
            model=make_model(x.shape[1],classes,kind,seed,torch.device("cpu"))
            fit(model,x,y,np.arange(len(y)),seed+111,lr,profile["central_epochs"],class_weights(y,classes,objective))
            v=validation_score(predict(model,xv),yv,rare,classes,benign)
            trials.append(dict(lr=lr,objective=objective,validation=v))
    winner=max(trials,key=lambda a:a["validation"]["selection_utility"])
    return dict(selected=winner,trials=trials)


def aggregate_states(states,base,counts,ev,method,cfg,aggregate_fn=aggregate):
    d,mask=flatten(states,base)
    step,log=aggregate_fn(d,mask,counts,ev,method,cfg)
    return rebuild(base,step,method.startswith("qfort") or method=="circular_fedavg"),log


def representation(model,states,base,counts,xr,yr,xv,updated,log,method,cfg,classes,
                   aggregate_fn=aggregate,reference_fn=reference_scores):
    if "theta" not in base:
        return None
    alternate=shifted(states)
    ev=reference_fn(model,alternate,base,xr,yr,classes,method,cfg)
    other,l2=aggregate_states(alternate,base,counts,ev,method,cfg,aggregate_fn)
    probe=xr if len(xr) else xv[:256]
    model.load_state_dict(updated);a=predict(model,probe)
    model.load_state_dict(other);b=predict(model,probe)
    return dict(max_logit_delta=float((a-b).abs().max()),radius_delta=abs(log["radius"]-l2["radius"]),
                fallback_changed=log["fallback"]!=l2["fallback"],
                max_weight_delta=None if log["weights"] is None else
                    float(np.max(np.abs(np.asarray(log["weights"])-np.asarray(l2["weights"])))))


def campaign(kind,method,seed,profile,spec,store,tuned,scaler,rare,target,
             x,y,val,calibration,population,capped,config,aggregate_fn=aggregate,
             reference_fn=reference_scores):
    name,pools,holders,ref,faults,fault=spec
    classes=len(store.classes);benign=store.classes.index("benign")
    xr,yr=tensors(store,ref,scaler) if len(ref) else (torch.empty((0,x.shape[1])),torch.empty(0,dtype=torch.long))
    model=make_model(x.shape[1],classes,kind,seed,torch.device("cpu"))
    base=snapshot(model);counts=np.array([len(p) for p in pools]);xv,yv=val
    target_count=np.array([int((y[p]==target).sum()) for p in pools],dtype=float)
    shares=target_count/target_count.sum()
    honest=np.array([i not in faults for i in range(len(pools))])
    baseline=counts*honest;baseline=baseline/baseline.sum();denom=float(baseline@shares)
    best=None;trace=[];started=time.perf_counter()
    for rnd in range(profile["rounds"]):
        states=[]
        for i,pool in enumerate(pools):
            model.load_state_dict(base)
            w=class_weights(y[pool],classes,tuned["objective"])
            state=fit(model,x,y,pool,seed+1009*rnd+i,tuned["lr"],profile["epochs"],w)
            if i in faults:
                state=perturb(state,base,seed,rnd,i,fault)
            states.append(state)
        ev=reference_fn(model,states,base,xr,yr,classes,method,config)
        new,log=aggregate_states(states,base,counts,ev,method,config,aggregate_fn)
        weight=None if log["weights"] is None else np.asarray(log["weights"])
        scale=np.asarray(log["clip_scales"])
        terms=None if weight is None else np.asarray(log["contribution_norms"])
        row=dict(round=rnd+1,**log,
                 reference_coverage=float(np.mean([e["coverage"] for e in ev])) if method in {"reference","qfort","qfort_adaptive"} else None,
                 fault_weight=None if weight is None else float(weight[~honest].sum()),
                 fault_direct_norm=None if terms is None else float(terms[~honest].sum()),
                 support_suppression=None if weight is None or not denom else 1-float((weight*scale*honest)@shares)/denom)
        if rnd in (0,profile["rounds"]-1):
            row["representation"]=representation(model,states,base,counts,xr,yr,xv,new,log,method,config,classes,
                                                     aggregate_fn,reference_fn)
            if method in {"qfort","qfort_adaptive"}:
                row["client_evidence"]=ev
        base=new;model.load_state_dict(base)
        v=validation_score(predict(model,xv),yv,rare,classes,benign)
        row.update(validation_macro_f1=v["macro_f1"],validation_rare_recall=v["rare_recall"],
                   validation_partial_auc=v["low_fpr_partial_auc"],selection_utility=v["selection_utility"])
        trace.append(row)
        if best is None or v["selection_utility"]>best[0]:
            best=(v["selection_utility"],rnd+1,snapshot(model),v)
    model.load_state_dict(best[2])
    xc,yc,wc,cc,pc=calibration
    cal_score,_,_=scores(predict(model,xc).numpy(),benign)
    thresholds=[threshold(cal_score,yc,wc,benign,t) for t in TARGETS]
    # Thresholds fixed before test predictions are produced.
    xt,yt,wt,ct,pt,group_w,ambiguous=population
    test_score,raw_pred,attack_pred=scores(predict(model,xt).numpy(),benign)
    raw=evaluate_views(raw_pred,yt,wt,group_w,ambiguous,classes,benign,rare,test_score)
    raw["flow"]["partial_auc_05"]=float(roc_auc_score(yt!=benign,test_score,sample_weight=wt,max_fpr=.05))
    raw["design_uncertainty"]=ratio_se(raw_pred!=benign,yt,wt,ct,pt,classes,benign)
    calibrated=[]
    for t in thresholds:
        cal_alert=cal_score>t["threshold"]
        t.update(ratio_se(cal_alert,yc,wc,cc,pc,classes,benign))
        pred=np.where(test_score>t["threshold"],attack_pred,benign)
        views=evaluate_views(pred,yt,wt,group_w,ambiguous,classes,benign,rare)
        views["design_uncertainty"]=ratio_se(pred!=benign,yt,wt,ct,pt,classes,benign)
        calibrated.append(dict(calibration=t,test=views))
    cap_x,cap_y=capped;cap_logits=predict(model,cap_x)
    cap_metrics=metrics(cap_logits,cap_y,rare,classes)
    _,capped_pred,_=scores(cap_logits.numpy(),benign)
    reps=[t["representation"] for t in trace if t.get("representation") is not None]
    def avg(field):
        vals=[t[field] for t in trace if t.get(field) is not None]
        return float(np.mean(vals)) if vals else None
    params=sum(p.numel() for p in model.parameters())
    payload=sum(v.numel()*v.element_size() for v in model.state_dict().values())
    result=dict(seed=seed,scenario=name,model=kind,method=method,selected_round=best[1],
                validation_utility=best[0],validation_macro_f1=best[3]["macro_f1"],
                validation_partial_auc=best[3]["low_fpr_partial_auc"],macro_f1=cap_metrics["macro_f1"],
                mcc=cap_metrics["mcc"],rare_recall=cap_metrics["rare_recall"],
                population_macro_f1=raw["flow"]["macro_f1"],population_mcc=raw["flow"]["mcc"],
                population_rare_recall=raw["flow"]["rare_recall"],population_fpr=raw["flow"]["fpr"],
                population_tpr=raw["flow"]["tpr"],population_precision=raw["flow"]["precision"],
                population_ap=raw["flow"]["average_precision"],population_auc=raw["flow"]["roc_auc"],
                population_partial_auc=raw["flow"]["partial_auc_05"],
                group_macro_f1=raw["group_balanced"]["macro_f1"],
                ambiguous_accuracy=raw["ambiguous"]["accuracy"] if raw["ambiguous"] else None,
                consistent_accuracy=raw["consistent"]["accuracy"] if raw["consistent"] else None,
                fallback_rate=float(np.mean([t["fallback"] for t in trace])),
                zero_step_rate=float(np.mean([t["zero_step"] for t in trace])),
                mean_reference_coverage=avg("reference_coverage"),mean_fault_weight=avg("fault_weight"),
                mean_fault_direct_norm=avg("fault_direct_norm"),mean_support_suppression=avg("support_suppression"),
                mean_effective_clients=avg("effective_clients"),mean_step_norm=avg("step_norm"),
                mean_reference_reliability=avg("reference_reliability"),mean_blend=avg("blend"),
                minimum_anchor_ratio=min([t["min_anchor_ratio"] for t in trace]) if method=="qfort_adaptive" else None,
                mean_clipped_fraction=float(np.mean([np.mean(np.asarray(t["clip_scales"])<1-1e-12) for t in trace])),
                target_kci=float((len(shares)*(shares@shares)-1)/(len(shares)-1)),
                max_representation_delta=max([r["max_logit_delta"] for r in reps]) if reps else None,
                max_radius_delta=max([r["radius_delta"] for r in reps]) if reps else None,
                seconds=time.perf_counter()-started,parameters=params,
                communication_payload_bytes=int(2*payload*len(pools)*profile["rounds"]),
                reference_pairs=len(ref),reference_groups=len(np.unique(ref[:,0])),
                target_class=store.classes[target],fault_clients=len(faults))
    for item in calibrated:
        t=item["calibration"];v=item["test"]["flow"];u=item["test"]["design_uncertainty"]
        tag="fpr01" if t["target_fpr"]==.01 else "fpr05"
        result[tag+"_calibration_fpr"]=t["calibration_fpr"]
        for field in ("fpr","tpr","precision","rare_recall","macro_f1","false_alerts"):
            result[tag+"_test_"+field]=v[field]
        for field in ("fpr_design_se","tpr_design_se"):
            result[tag+"_test_"+field]=u[field]
    obj=dict(result=result,trajectory=trace,capped_test=cap_metrics,population_argmax=raw,calibrated_test=calibrated)
    # Local-only score evidence permits exact threshold/metric recomputation;
    # labels and weights are in the shared holdout membership file.
    evidence_arrays=dict(calibration_score=cal_score,test_score=test_score,
                         test_argmax=raw_pred,test_attack_argmax=attack_pred,capped_argmax=capped_pred)
    return obj,evidence_arrays


def run(args, *, methods=METHODS, version=VERSION, profile_override=None,
        profile_name="ambiguity_inclusive_development", holdout_seed=HOLDOUT_SEED,
        interpretation="retrospectively motivated development, not independent confirmatory replication",
        aggregate_fn=aggregate, reference_fn=reference_scores, protocol_metadata=None,
        store_validator=None, show_metrics=True):
    """Execute the frozen matched matrix; later protocols supply explicit controls."""
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    profile=profile_override if profile_override is not None else (SMOKE if args.synthetic else PROFILE);cfg=Config()
    store,source=(synthetic_store(),{"dataset":"synthetic"}) if args.synthetic else load_store(args.dataset)
    if store_validator is not None and not args.synthetic:
        store_validator(store,source)
    splits=outer_split(store,seed=holdout_seed)
    for seed in profile["seeds"]:
        seed_design(store,splits,seed,profile)
    cal_ids,cw,cc,cp,ca=population_sample(store,splits["calibration"],profile["population_cap"],holdout_seed+900)
    test_ids,tw,tc,tp,ta=population_sample(store,splits["test"],profile["population_cap"],holdout_seed+901)
    capped_ids=class_pairs(store,splits["test"],profile["caps"]["test"],holdout_seed+902)
    nlabels=np.count_nonzero(store.hist[test_ids[:,0]],axis=1);ambiguous=nlabels>1
    group_w=1/(nlabels*tp)
    if run_git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Commit tracked changes before training")
    manifest=dict(version=version,commit=commit(),profile="smoke" if args.synthetic else profile_name,
        source=source,configuration=profile,holdout_seed=holdout_seed,aggregation=asdict(cfg),max_blend=MAX_BLEND,
        radius_rule="all_norm_median",fpr_targets=list(TARGETS),selection_rule="0.5_macro_f1+0.5_standardized_partial_auc_0.05",
        device="cpu",python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
        sklearn=package_version("scikit-learn"),pennylane=package_version("pennylane"),platform=platform.platform(),
        expected_runs=expected_count(profile,methods),publication_eligible=False,
        interpretation=interpretation)
    if protocol_metadata is not None:
        manifest["protocol"]=protocol_metadata
    manifest=json.loads(json.dumps(manifest));out=Path(args.out).resolve()
    if out.exists():
        if not args.resume or read_json(out/"manifest.json")!=manifest:
            raise ValueError("Output exists or resume manifest mismatch")
        if (out/"sha256.json").exists():
            verify(out);print("Already completed and verified");return
    else:
        out.mkdir(parents=True);write_json(out/"manifest.json",manifest)
    write_json(out/"data_audit.json",store.audit);write_json(out/"quantum_parity.json",parity_report())
    write_json(out/"holdout_audit.json",dict(splits={k:dict(sha256=fingerprint(ids),
        **histogram_audit(store.hist[ids],store.classes)) for k,ids in splits.items()},
        calibration=dict(audit=ca,selected_sha256=fingerprint(cal_ids)),
        population_test=dict(audit=ta,selected_sha256=fingerprint(test_ids)),
        capped_test_sha256=fingerprint(capped_ids)))
    atomic_npz(out/"holdout_memberships.npz",**splits,calibration_selected=cal_ids,test_selected=test_ids,
               capped_test=capped_ids,calibration_weights=cw,test_weights=tw,
               calibration_counts=cc,test_counts=tc,calibration_pi=cp,test_pi=tp,
               test_group_weights=group_w,test_ambiguous=ambiguous)
    results=[];keys=[]
    for seed in profile["seeds"]:
        train,val,rare,target,specs,scaler,audit=seed_design(store,splits,seed,profile)
        x,y=tensors(store,train,scaler);xv,yv=tensors(store,val,scaler)
        xc,yc=tensors(store,cal_ids,scaler);xt,yt=tensors(store,test_ids,scaler);cap=tensors(store,capped_ids,scaler)
        folder=out/f"seed_{seed}";write_json(folder/"audit.json",audit)
        atomic_npz(folder/"groups.npz",train=train,validation=val)
        for kind in MODELS:
            tune_path=folder/f"tuning_{kind}.json"
            if not tune_path.exists():
                write_json(tune_path,tune(kind,x,y,xv,yv,rare,len(store.classes),store.classes.index("benign"),seed,profile))
            tuned=read_json(tune_path)["selected"]
            for spec in specs:
                name,pools,holders,ref,faults,fault=spec;cell=folder/name
                write_json(cell/"design.json",dict(scenario=name,reference_pairs=len(ref),reference_groups=len(np.unique(ref[:,0])),
                    faults=faults,fault=fault,holders=holders.tolist(),target=store.classes[target],
                    reference_support=np.bincount(ref[:,1],minlength=len(store.classes)).tolist(),
                    client_counts=[np.bincount(y[p].numpy(),minlength=len(store.classes)).tolist() for p in pools]))
                atomic_npz(cell/"partition.npz",reference=ref,**{f"client_{i}":p for i,p in enumerate(pools)})
                for method in methods:
                    key=(seed,name,kind,method);path=cell/f"{kind}_{method}.json";pred_path=cell/f"{kind}_{method}_predictions.npz"
                    if path.exists():
                        obj=read_json(path);r=obj["result"]
                        if (tuple(r[k] for k in ("seed","scenario","model","method"))!=key or
                            len(obj["trajectory"])!=profile["rounds"] or not pred_path.exists() or
                            obj["prediction_sha256"]!=digest(pred_path)):
                            raise ValueError("Invalid completed checkpoint")
                    else:
                        obj,arrays=campaign(kind,method,seed,profile,spec,store,tuned,scaler,rare,target,x,y,(xv,yv),
                            (xc,yc.numpy(),cw,cc,cp),(xt,yt.numpy(),tw,tc,tp,group_w,ambiguous),cap,cfg,
                            aggregate_fn,reference_fn)
                        atomic_npz(pred_path,**arrays);obj["prediction_sha256"]=digest(pred_path)
                        write_json(path,obj);r=obj["result"]
                        print(json.dumps(r,allow_nan=False) if show_metrics else f"Completed {key}",flush=True)
                    results.append(r);keys.append(key)
    if len(keys)!=expected_count(profile,methods) or len(set(keys))!=len(keys):
        raise ArithmeticError("Incomplete matrix")
    frame=pd.DataFrame(results);frame.to_csv(out/"metrics.csv",index=False,lineterminator="\n")
    fields=["macro_f1","mcc","rare_recall","population_macro_f1","population_mcc","population_rare_recall",
            "population_fpr","population_tpr","population_ap","population_partial_auc","group_macro_f1",
            "ambiguous_accuracy","consistent_accuracy","fpr01_test_fpr","fpr01_test_tpr","fpr01_test_rare_recall",
            "fpr01_test_precision","fpr05_test_fpr","fpr05_test_tpr","fpr05_test_rare_recall",
            "mean_support_suppression","mean_fault_direct_norm","mean_reference_reliability","mean_blend",
            "minimum_anchor_ratio","fallback_rate","zero_step_rate","seconds"]
    frame.groupby(["scenario","model","method"])[fields].mean().reset_index().to_csv(out/"summary.csv",index=False,lineterminator="\n")
    # Paired against each contemporaneous control; aggregate first within seed.
    pair_keys=["seed","scenario","model"];new=frame[frame.method=="qfort_adaptive"][pair_keys+fields]
    paired=[]
    for method in methods:
        if method=="qfort_adaptive":continue
        base=frame[frame.method==method][pair_keys+fields]
        p=new.merge(base,on=pair_keys,suffixes=("_adaptive","_control"),validate="one_to_one")
        p.insert(3,"comparator",method)
        for field in fields:
            p["delta_"+field]=p[field+"_adaptive"]-p[field+"_control"]
        paired.append(p)
    pairs=pd.concat(paired,ignore_index=True);pairs.to_csv(out/"paired_comparisons.csv",index=False,lineterminator="\n")
    pairs.groupby(["seed","model","comparator"])[["delta_"+f for f in fields]].mean().reset_index().to_csv(
        out/"paired_seed_summary.csv",index=False,lineterminator="\n")
    write_json(out/"completion.json",dict(runs=len(results),rounds=len(results)*profile["rounds"],
               publication_eligible=False,external=not args.synthetic))
    seal(out);verify(out);print(f"COMPLETE: {len(results)} runs, {len(results)*profile['rounds']} rounds; {out}")


def main():
    p=argparse.ArgumentParser(description=__doc__);sources=p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dataset",choices=EXTERNAL);sources.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",required=True);p.add_argument("--resume",action="store_true");run(p.parse_args())


if __name__=="__main__":
    main()

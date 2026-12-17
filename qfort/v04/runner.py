"""One external replication campaign per source, with sealed results and resume."""
import argparse
import json
import math
import platform
from importlib.metadata import version as package_version
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qfort.run import snapshot, commit
from qfort.v02.runner import (run_git,make_model,predict,metrics,ce,fit,tune,
                             class_weights,atomic_npz)
from qfort.v02.model import parity_report
from qfort.v02.io import write_json,read_json,seal,verify
from qfort.v03.runner import flatten,rebuild
from . import VERSION
from .aggregation import aggregate,Config,evidence
from .calibration import choose_threshold,evaluate,TARGETS
from .data import (EXTERNAL,PROFILE,SMOKE,HOLDOUT_SEED,outer_split,seed_design,
                   capped_sample,population_sample,load_store,synthetic_store,fingerprint)

MODELS=("mlp","periodic","quantum","quantum_noent")
COMMON=("fedavg","median","trimmed","reference","cosine_trust","qfort")
PRIMARY={"mlp":COMMON,"periodic":COMMON,
         "quantum":COMMON+("qfort_no_specialist","qfort_uniform"),
         "quantum_noent":("fedavg","qfort")}
SCENARIO_NAMES=("iid_clean","non_iid_clean","concentrated_clean","concentrated_missing",
                "stale_full","stale_missing","reverse_full","reverse_missing",
                "reference_empty","representation_shift","noise_40_missing")


def methods(scenario,kind):
    if scenario=="reference_empty":
        return ("fedavg","qfort")
    if scenario=="representation_shift":
        return () if kind=="mlp" else ("fedavg","qfort","qfort_euclidean")
    if scenario=="noise_40_missing":
        return ("fedavg","qfort") if kind=="quantum_noent" else ("fedavg","median","qfort")
    return PRIMARY[kind]


def expected_count(profile):
    names=SCENARIO_NAMES if profile["rounds"]!=2 else (
        "concentrated_clean","stale_missing","reference_empty","representation_shift","noise_40_missing")
    return len(profile["seeds"])*sum(len(methods(s,m)) for s in names for m in MODELS)


def tensors(store,ids,scaler):
    return torch.from_numpy(scaler.transform(store.x[ids]).astype(np.float32)),torch.from_numpy(store.y[ids].astype(np.int64))


def reference_scores(model,states,base,xr,yr,classes,method,cfg):
    if len(xr)==0 or method in {"fedavg","median","trimmed","cosine_trust"}:
        return [evidence([],[],classes,cfg) for _ in states]
    model.load_state_dict(base);before=ce(model,xr,yr);out=[]
    for state in states:
        model.load_state_dict(state)
        out.append(evidence(before-ce(model,xr,yr),yr.numpy(),classes,cfg))
    return out


def aggregate_states(states,base,counts,ev,method,cfg,root):
    d,mask=flatten(states,base)
    step,log=aggregate(d,mask,counts,ev,method,cfg,root)
    return rebuild(base,step,method.startswith("qfort") and method!="qfort_euclidean"),log


def shifted(states):
    other=[{k:v.clone() for k,v in st.items()} for st in states]
    if "theta" in other[0]:
        other[0]["theta"].view(-1)[0]+=2*math.pi
    return other


def representation(model,states,base,counts,xr,yr,xv,updated,log,method,cfg,root,classes):
    if "theta" not in base:
        return None
    alternate=shifted(states)
    ev=reference_scores(model,alternate,base,xr,yr,classes,method,cfg)
    other,l2=aggregate_states(alternate,base,counts,ev,method,cfg,root)
    # Use validation only when the server reference is empty. No test access.
    probe=xr if len(xr) else xv[:256]
    model.load_state_dict(updated);a=predict(model,probe)
    model.load_state_dict(other);b=predict(model,probe)
    return dict(max_logit_delta=float((a-b).abs().max()),radius_delta=abs(log["radius"]-l2["radius"]),
                fallback_changed=log["fallback"]!=l2["fallback"],
                max_weight_delta=None if log["weights"] is None else float(np.max(np.abs(np.array(log["weights"])-np.array(l2["weights"])))),
                original_first_client_norm=log["raw_norms"][0],shifted_first_client_norm=l2["raw_norms"][0])


def perturb(state,base,seed,rnd,index,fault):
    if fault=="none":
        return state
    if fault=="stale":
        return {k:v.clone() for k,v in base.items()}
    if fault=="reverse":
        return {k:2*base[k]-v for k,v in state.items()}
    if fault=="noise":
        # Simulated random parameter fault, not a real traffic manipulation.
        delta,_=flatten([state],base);radius=min(2.,float(np.linalg.norm(delta[0])))
        v=np.random.default_rng(seed+1000003*(rnd+1)+index).normal(size=delta.shape[1])
        v*=radius/max(np.linalg.norm(v),1e-30)
        return rebuild(base,v,False)
    raise ValueError(fault)


def campaign(kind,method,seed,profile,spec,store,train,tuned,scaler,rare,target,
             x,y,val,calibration,population,capped,config):
    name,pools,holders,ref,faults,fault,inject_shift=spec
    classes=len(store.classes);benign=store.classes.index("benign")
    xref,yref=tensors(store,ref,scaler) if len(ref) else (
        torch.empty((0,x.shape[1]),dtype=x.dtype),torch.empty(0,dtype=torch.long))
    device=torch.device("cpu"); model=make_model(x.shape[1],classes,kind,seed,device)
    base=snapshot(model);counts=np.array([len(p) for p in pools])
    xval,yval=val
    target_count=np.array([int((y[p]==target).sum()) for p in pools],dtype=float)
    shares=target_count/target_count.sum()
    honest=np.array([i not in faults for i in range(len(pools))])
    honest_baseline=counts*honest;honest_baseline=honest_baseline/honest_baseline.sum()
    denom=float(honest_baseline@shares)
    best=None;trace=[];started=time.perf_counter()
    for rnd in range(profile["rounds"]):
        states=[]
        for i,pool in enumerate(pools):
            model.load_state_dict(base)
            # Training objective derived from local labels only; equal rule for all.
            w=class_weights(y[pool],classes,tuned["objective"])
            state=fit(model,x,y,pool,seed+1009*rnd+i,tuned["lr"],profile["epochs"],w)
            if i in faults:
                state=perturb(state,base,seed,rnd,i,fault)
            states.append(state)
        if inject_shift:
            states=shifted(states)
        root=None
        if method=="cosine_trust" and len(xref):
            model.load_state_dict(base)
            state=fit(model,xref,yref,np.arange(len(xref)),seed+900001+rnd,tuned["lr"],1,torch.ones(classes))
            root=flatten([state],base)[0][0]
        ev=reference_scores(model,states,base,xref,yref,classes,method,config)
        new,log=aggregate_states(states,base,counts,ev,method,config,root)
        w=None if log["weights"] is None else np.asarray(log["weights"])
        scale=np.asarray(log["clip_scales"])
        terms=None if w is None else np.asarray(log["contribution_norms"])
        row=dict(round=rnd+1,**log,reference_coverage=float(np.mean([e["coverage"] for e in ev]))
                 if method not in {"fedavg","median","trimmed","cosine_trust"} else None,
                 fault_weight=None if w is None else float(w[~honest].sum()),
                 fault_direct_norm=None if terms is None else float(terms[~honest].sum()),
                 support_suppression=None if w is None or not denom else 1-float((w*scale*honest)@shares)/denom)
        if rnd in {0,profile["rounds"]-1}:
            row["representation"]=representation(model,states,base,counts,xref,yref,xval,new,log,method,config,root,classes)
            if method.startswith("qfort"):
                row["client_evidence"]=ev
        base=new;model.load_state_dict(base)
        v=metrics(predict(model,xval),yval,rare,classes)
        row.update(validation_macro_f1=v["macro_f1"],validation_rare_recall=v["rare_recall"])
        trace.append(row)
        if best is None or v["macro_f1"]>best[0]:
            best=(v["macro_f1"],rnd+1,snapshot(model))
    model.load_state_dict(best[2])
    # Checkpoint selected only from validation; calibration thresholds fixed before
    # any test evaluation. Test predictions reused for the predeclared views.
    xc,yc,wc=calibration
    cal_logits=predict(model,xc).numpy()
    thresholds=[choose_threshold(cal_logits,yc,wc,benign,a) for a in TARGETS]
    xt,yt,wt=population
    test_logits=predict(model,xt).numpy()
    raw=evaluate(test_logits,yt,wt,benign,rare,ranks=True)
    calibrated=[]
    for t in thresholds:
        v=evaluate(test_logits,yt,wt,benign,rare,t["threshold"])
        calibrated.append(dict(calibration=t,test=v))
    cap_x,cap_y=capped
    capped_metrics=metrics(predict(model,cap_x),cap_y,rare,classes)
    params=sum(p.numel() for p in model.parameters())
    payload=sum(p.numel()*p.element_size() for p in model.state_dict().values())
    reprs=[t["representation"] for t in trace if t.get("representation") is not None]
    def mean_available(field):
        values=[t[field] for t in trace if t.get(field) is not None]
        return float(np.mean(values)) if values else None

    result=dict(seed=seed,scenario=name,model=kind,method=method,selected_round=best[1],
        validation_macro_f1=best[0],macro_f1=capped_metrics["macro_f1"],mcc=capped_metrics["mcc"],
        rare_recall=capped_metrics["rare_recall"],population_macro_f1=raw["macro_f1"],
        population_mcc=raw["mcc"],population_rare_recall=raw["rare_recall"],population_fpr=raw["fpr"],
        population_tpr=raw["tpr"],population_precision=raw["precision"],population_ap=raw["average_precision"],
        population_auc=raw["roc_auc"],fallback_rate=float(np.mean([t["fallback"] for t in trace])),
        zero_step_rate=float(np.mean([t["zero_step"] for t in trace])),
        mean_reference_coverage=mean_available("reference_coverage"),
        mean_fault_weight=mean_available("fault_weight"),
        mean_fault_direct_norm=mean_available("fault_direct_norm"),
        mean_support_suppression=mean_available("support_suppression"),
        mean_effective_clients=mean_available("effective_clients"),
        mean_step_norm=mean_available("step_norm"),
        mean_clipped_fraction=float(np.mean([np.mean(np.asarray(t["clip_scales"])<1-1e-12) for t in trace])),
        target_kci=float((len(shares)*(shares@shares)-1)/(len(shares)-1)),
        max_representation_delta=max([r["max_logit_delta"] for r in reprs]) if reprs else None,
        max_radius_delta=max([r["radius_delta"] for r in reprs]) if reprs else None,
        seconds=time.perf_counter()-started,parameters=params,communication_payload_bytes=int(2*payload*len(pools)*profile["rounds"]),
        reference_groups=len(ref),target_class=store.classes[target],fault_clients=len(faults))
    for d in calibrated:
        tag="fpr01" if d["calibration"]["target_fpr"]==.01 else "fpr05"
        result[tag+"_calibration_fpr"]=d["calibration"]["calibration_fpr"]
        result[tag+"_test_fpr"]=d["test"]["fpr"];result[tag+"_test_tpr"]=d["test"]["tpr"]
        result[tag+"_test_precision"]=d["test"]["precision"]
        result[tag+"_test_rare_recall"]=d["test"]["rare_recall"]
        result[tag+"_test_macro_f1"]=d["test"]["macro_f1"]
        result[tag+"_test_false_alerts"]=d["test"]["false_alerts"]
    return dict(result=result,trajectory=trace,capped_test=capped_metrics,
                population_argmax=raw,calibrated_test=calibrated)


def run(args):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    profile=SMOKE if args.synthetic else PROFILE;config=Config()
    store,source=(synthetic_store(),{"dataset":"synthetic"}) if args.synthetic else load_store(args.dataset)
    splits=outer_split(store)
    # Qualify all seed plans before performing any training.
    for seed in profile["seeds"]:
        seed_design(store,splits,seed,profile)
    calibration_ids,cal_w,cal_audit=population_sample(store,splits["calibration"],profile["population_cap"],HOLDOUT_SEED+900)
    test_ids,test_w,test_audit=population_sample(store,splits["test"],profile["population_cap"],HOLDOUT_SEED+901)
    cap_ids=capped_sample(store,splits["test"],profile["caps"]["test"],HOLDOUT_SEED+902)
    if run_git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Commit tracked changes before running")
    out=Path(args.out).resolve()
    manifest=dict(version=VERSION,commit=commit(),profile="smoke" if args.synthetic else "external_replication",
        source=source,configuration=profile,holdout_seed=HOLDOUT_SEED,aggregation=asdict(config),
        radius_rule="all_norm_median",fpr_targets=list(TARGETS),python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=package_version("scikit-learn"),pennylane=package_version("pennylane"),platform=platform.platform(),device="cpu",
        expected_runs=expected_count(profile),publication_eligible=False,
        interpretation="predeclared external replication candidate; independent audit required")
    manifest=json.loads(json.dumps(manifest))
    if out.exists():
        if not args.resume or read_json(out/"manifest.json")!=manifest:
            raise ValueError("Output exists or resume manifest mismatch")
        if (out/"sha256.json").exists():
            verify(out);print("Already completed and verified");return
    else:
        out.mkdir(parents=True);write_json(out/"manifest.json",manifest)
    write_json(out/"data_audit.json",store.audit)
    write_json(out/"quantum_parity.json",parity_report())
    write_json(out/"holdout_audit.json",dict(splits={k:dict(groups=len(a),sha256=fingerprint(a),
        class_groups=np.bincount(store.y[a],minlength=len(store.classes)).tolist(),
        class_rows=np.bincount(store.y[a],weights=store.count[a],minlength=len(store.classes)).astype(np.int64).tolist())
        for k,a in splits.items()},
        calibration=dict(audit=cal_audit,selected_sha256=fingerprint(calibration_ids)),
        population_test=dict(audit=test_audit,selected_sha256=fingerprint(test_ids)),capped_test_sha256=fingerprint(cap_ids)))
    atomic_npz(out/"holdout_memberships.npz",**splits,calibration_selected=calibration_ids,test_selected=test_ids,
               capped_test=cap_ids,calibration_weights=cal_w,test_weights=test_w)
    results=[];keys=[]
    for seed in profile["seeds"]:
        train,val,rare,target,specs,scaler,audit=seed_design(store,splits,seed,profile)
        x,y=tensors(store,train,scaler);xv,yv=tensors(store,val,scaler)
        xc,yc=tensors(store,calibration_ids,scaler);xt,yt=tensors(store,test_ids,scaler)
        cap=tensors(store,cap_ids,scaler)
        folder=out/f"seed_{seed}"
        write_json(folder/"audit.json",audit);atomic_npz(folder/"groups.npz",train=train,validation=val)
        for kind in MODELS:
            tune_path=folder/f"tuning_{kind}.json"
            if tune_path.exists():
                tuned=read_json(tune_path)["selected"]
            else:
                tuned,_,trials=tune(kind,{"train":x,"validation":xv},{"train":y,"validation":yv},
                                   rare,len(store.classes),seed,profile,torch.device("cpu"))
                write_json(tune_path,dict(selected=tuned,trials=trials))
            for spec in specs:
                name,pools,holders,ref,faults,fault,inj=spec
                chosen=methods(name,kind)
                if not chosen:
                    continue
                cell=folder/name
                write_json(cell/"design.json",dict(scenario=name,reference_groups=len(ref),faults=faults,
                    fault=fault,shift=inj,holders=holders.tolist(),target=store.classes[target],
                    reference_support=np.bincount(store.y[ref],minlength=len(store.classes)).tolist(),
                    client_counts=[np.bincount(y[p].numpy(),minlength=len(store.classes)).tolist() for p in pools]))
                atomic_npz(cell/"partition.npz",reference=ref,**{f"client_{i}":p for i,p in enumerate(pools)})
                for method in chosen:
                    key=(seed,name,kind,method); path=cell/f"{kind}_{method}.json"
                    if path.exists():
                        obj=read_json(path);r=obj["result"]
                        if tuple(r[k] for k in ("seed","scenario","model","method"))!=key or len(obj["trajectory"])!=profile["rounds"]:
                            raise ValueError("Invalid completed checkpoint")
                    else:
                        obj=campaign(kind,method,seed,profile,spec,store,train,tuned,scaler,rare,target,
                                     x,y,(xv,yv),(xc,yc.numpy(),cal_w),(xt,yt.numpy(),test_w),cap,config)
                        write_json(path,obj);r=obj["result"]
                        print(json.dumps(r,allow_nan=False),flush=True)
                    results.append(r);keys.append(key)
    if len(results)!=expected_count(profile) or len(keys)!=len(set(keys)):
        raise ValueError("Incomplete experiment matrix")
    frame=pd.DataFrame(results)
    frame.to_csv(out/"metrics.csv",index=False,lineterminator="\n")
    fields=["macro_f1","mcc","rare_recall","population_fpr","population_tpr","population_ap",
            "fpr01_test_fpr","fpr01_test_tpr","fpr01_test_precision","fpr05_test_fpr","fpr05_test_tpr",
            "zero_step_rate","fallback_rate","seconds"]
    frame.groupby(["scenario","model","method"],sort=True)[fields].mean().reset_index().to_csv(
        out/"summary.csv",index=False,lineterminator="\n")
    diagnostics=["mean_reference_coverage","mean_fault_weight","mean_fault_direct_norm",
                 "mean_support_suppression","mean_effective_clients","mean_step_norm",
                 "mean_clipped_fraction","target_kci","max_representation_delta","max_radius_delta"]
    frame.groupby(["scenario","model","method"],sort=True)[diagnostics].mean().reset_index().to_csv(
        out/"diagnostic_summary.csv",index=False,lineterminator="\n")
    pair_keys=["seed","scenario","model"]
    baseline=frame[frame.method=="fedavg"][pair_keys+fields]
    paired=frame.merge(baseline,on=pair_keys,suffixes=("","_fedavg"),validate="many_to_one")
    for field in fields:
        paired["delta_"+field]=paired[field]-paired[field+"_fedavg"]
    paired.to_csv(out/"paired_fedavg.csv",index=False,lineterminator="\n")
    primary=paired[paired.scenario.isin(SCENARIO_NAMES[:8]) & (paired.method=="qfort")]
    primary.groupby(["seed","model"])[["delta_"+f for f in fields]].mean().reset_index().to_csv(
        out/"primary_seed_summary.csv",index=False,lineterminator="\n")
    write_json(out/"completion.json",dict(runs=len(results),rounds=len(results)*profile["rounds"],
               publication_eligible=False,external=not args.synthetic))
    seal(out);verify(out)
    print(f"COMPLETE: {len(results)} runs, {len(results)*profile['rounds']} rounds; {out}")


def main():
    p=argparse.ArgumentParser(description=__doc__);sources=p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dataset",choices=EXTERNAL);sources.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",required=True);p.add_argument("--resume",action="store_true")
    run(p.parse_args())


if __name__=="__main__":
    main()

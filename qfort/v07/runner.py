"""One locked external comparative campaign; resume at verified cell boundaries."""
import argparse
from importlib.metadata import version
from pathlib import Path
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from qfort.run import commit, snapshot
from qfort.v02.io import digest, read_json, write_json, seal, verify
from qfort.v02.model import parity_report
from qfort.v02.runner import atomic_npz, make_model, predict, run_git
from qfort.v05.data import (synthetic_store, outer_split, seed_design, population_sample,
                            fingerprint, histogram_audit)
from qfort.v05.runner import tensors, validation_score
from qfort.v05.evaluation import scores, threshold, evaluate_views
from . import VERSION
from .data import source_files, fingerprint_source, load_store, identify_layout, layout_views, validate_headers
from .optim import FederatedOptimizer, fit_sgd
from .protocol import (PROFILE, SMOKE, HOLDOUT_SEED, MODELS, METHODS, COMPACT_MODELS,
                       COMPACT_METHODS, LR_GRID, SCENARIOS, GATE, PRIORS, VIEWS)


def matrix(view, synthetic):
    if synthetic:
        return ("mlp","quantum"), METHODS
    return (MODELS,METHODS) if view=="rich" else (COMPACT_MODELS,COMPACT_METHODS)


def gate(metrics):
    return bool(metrics["fpr"] <= GATE["fpr"] and metrics["tpr"] >= GATE["tpr"]
                and metrics["rare_recall"] >= GATE["rare_recall"])


def prior_precision(fpr, tpr, prior):
    mass = prior*tpr + (1-prior)*fpr
    return prior*tpr/mass if mass else None


def evaluate_outputs(cal_logits, test_logits, holdout, classes, benign, rare):
    yc, wc, yt, wt, gw, mixed = holdout
    cal, _, _ = scores(cal_logits, benign)
    score, argmax, attack = scores(test_logits, benign)
    values = evaluate_views(argmax, yt, wt, gw, mixed, classes, benign, rare, score)
    operational = []
    for target in (.01,.05):
        t = threshold(cal,yc,wc,benign,target)
        pred = np.where(score > t["threshold"], attack, benign)
        v = evaluate_views(pred,yt,wt,gw,mixed,classes,benign,rare)
        flow = v["flow"]
        operational.append(dict(calibration=t, test=v, operational_gate=gate(flow) if target==.01 else None,
            prior_precision={str(p):prior_precision(flow["fpr"],flow["tpr"],p) for p in PRIORS}))
    return dict(raw=values,operating_points=operational), dict(
        calibration_score=cal,test_score=score,test_argmax=argmax,test_attack_argmax=attack)


def model_instance(x, classes, kind, seed):
    return make_model(x.shape[1],classes,kind,seed,torch.device("cpu"))


def selected_fit(kind,x,y,val,ids,classes,benign,rare,seed,lr,epochs):
    model = model_instance(x,classes,kind,seed)
    best = None
    for epoch in range(epochs):
        fit_sgd(model,x,y,ids,seed+1009*epoch,lr)
        v = validation_score(predict(model,val[0]),val[1],rare,classes,benign)
        if best is None or v["selection_utility"] > best[0]:
            best = (v["selection_utility"],snapshot(model),epoch+1)
    model.load_state_dict(best[1])
    return model,best[0],best[2]


def tune(kind,x,y,val,classes,benign,rare,seed,profile):
    trials = []
    for lr in LR_GRID:
        _,u,e = selected_fit(kind,x,y,val,np.arange(len(y)),classes,benign,rare,seed,lr,
                             profile["central_epochs"])
        trials.append(dict(lr=lr,validation_utility=u,selected_epoch=e))
    return dict(selected=max(trials,key=lambda z:z["validation_utility"]),trials=trials)


def fed_cell(kind,method,seed,profile,spec,x,y,val,xr,yr,xc,xt,holdout,classes,benign,rare,target,lr):
    _,pools,_,_,faults,fault = spec
    model = model_instance(x,classes,kind,seed)
    optimizer = FederatedOptimizer(model,method,len(pools),[len(p) for p in pools],y,classes)
    counts = np.array([len(p) for p in pools])
    shares = np.array([int((y[p]==target).sum()) for p in pools],dtype=float)
    shares /= shares.sum()
    honest = np.ones(len(pools),dtype=bool); honest[faults] = False
    anchor = counts/counts.sum()
    honest_mass = float(anchor[honest]@shares[honest])
    best = None
    trace = []
    for rnd in range(profile["rounds"]):
        log = optimizer.round(model,x,y,pools,xr,yr,faults,fault,seed,rnd,lr)
        v = validation_score(predict(model,val[0]),val[1],rare,classes,benign)
        w = log.get("weights")
        if w is not None:
            w = np.asarray(w)
            s = np.asarray(log["clip_scales"])
            log["honest_target_mass_ratio"] = float((w*s)[honest]@shares[honest]/honest_mass) if honest_mass else None
            log["fault_weight"] = float(w[~honest].sum())
        else:
            log["honest_target_mass_ratio"] = None
            log["fault_weight"] = None
        trace.append(dict(round=rnd+1,validation_utility=v["selection_utility"],**log))
        if best is None or v["selection_utility"] > best[0]:
            best = (v["selection_utility"],rnd+1,snapshot(model))
    model.load_state_dict(best[2])
    obj,arrays = evaluate_outputs(predict(model,xc).numpy(),predict(model,xt).numpy(),holdout,classes,benign,rare)
    obj.update(trajectory=trace,selected_round=best[1],validation_utility=best[0],
               parameters=sum(p.numel() for p in model.parameters()),
               model_control_bytes=sum(t["model_control_bytes"] for t in trace),
               local_steps=sum(t["local_steps"] for t in trace))
    return obj,arrays


def control_cell(kind,method,seed,profile,x,y,val,pools,xc,xt,holdout,classes,benign,rare,lr):
    if method=="central_hgb":
        candidates = []
        for leaves in (15,31):
            model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=leaves,
                learning_rate=.1,early_stopping=False,random_state=seed)
            model.fit(x.numpy(),y.numpy())
            def logits(z):
                return np.log(np.clip(model.predict_proba(z.numpy()),1e-15,1))
            v = validation_score(torch.from_numpy(logits(val[0])),val[1],rare,classes,benign)
            candidates.append((v["selection_utility"],model,leaves))
        utility,model,leaves = max(candidates,key=lambda z:z[0])
        cal = np.log(np.clip(model.predict_proba(xc.numpy()),1e-15,1))
        test = np.log(np.clip(model.predict_proba(xt.numpy()),1e-15,1))
        obj,arr = evaluate_outputs(cal,test,holdout,classes,benign,rare)
        obj.update(validation_utility=utility,selected_tree_leaves=leaves,parameters=None,model_control_bytes=0)
        return obj,arr
    if method=="central_sgd":
        m,u,e = selected_fit(kind,x,y,val,np.arange(len(y)),classes,benign,rare,seed,lr,profile["rounds"])
        obj,arr = evaluate_outputs(predict(m,xc).numpy(),predict(m,xt).numpy(),holdout,classes,benign,rare)
        obj.update(validation_utility=u,selected_round=e,parameters=sum(p.numel() for p in m.parameters()),
                   model_control_bytes=0)
        return obj,arr
    # Independently trained local models; weighted logit ensemble is an extra
    # inference-time oracle. Individual local evaluation is also retained.
    cal, test, individual = [], [], []
    for i,pool in enumerate(pools):
        m,u,e = selected_fit(kind,x,y,val,pool,classes,benign,rare,seed+i,lr,profile["rounds"])
        a,b = predict(m,xc).numpy(),predict(m,xt).numpy()
        result,_ = evaluate_outputs(a,b,holdout,classes,benign,rare)
        individual.append(dict(client=i,selected_epoch=e,validation_utility=u,**result))
        cal.append(a);test.append(b)
    weights = np.array([len(p) for p in pools],dtype=float)
    obj,arr = evaluate_outputs(np.average(cal,axis=0,weights=weights),
                              np.average(test,axis=0,weights=weights),holdout,classes,benign,rare)
    obj.update(individual_local=individual,parameters=sum(p.numel() for p in m.parameters())*len(pools),
               model_control_bytes=0,ensemble_inference_models=len(pools))
    return obj,arr


def create_or_resume(path, key, execute):
    pred = path.with_name(path.stem+"_predictions.npz")
    if path.exists():
        obj = read_json(path)
        if obj["key"] != list(key) or not pred.exists() or digest(pred) != obj["prediction_sha256"]:
            raise ValueError("Corrupted cell checkpoint")
        return obj
    start = time.perf_counter()
    obj,arrays = execute()
    atomic_npz(pred,**arrays)
    obj.update(key=list(key),seconds=time.perf_counter()-start,prediction_sha256=digest(pred))
    write_json(path,obj)
    print("Completed",key,flush=True)
    return obj


def metric_row(obj):
    view,seed,scenario,model,method = obj["key"]
    raw=obj["raw"]; low=obj["operating_points"][0]; t=low["test"]["flow"]
    row=dict(view=view,seed=seed,scenario=scenario,model=model,method=method,
             flow_macro_f1=raw["flow"]["macro_f1"],group_macro_f1=raw["group_balanced"]["macro_f1"],
             flow_mcc=raw["flow"]["mcc"],flow_rare_recall=raw["flow"]["rare_recall"],
             flow_average_precision=raw["flow"]["average_precision"],
             fpr01=t["fpr"],tpr01=t["tpr"],rare01=t["rare_recall"],precision01=t["precision"],
             gate01=low["operational_gate"],cal_fpr01=low["calibration"]["calibration_fpr"],
             threshold01=low["calibration"]["threshold"],seconds=obj["seconds"],
             parameters=obj.get("parameters"),model_control_bytes=obj["model_control_bytes"])
    for p,v in low["prior_precision"].items():
        row[f"precision_prior_{p}"]=v
    trace=obj.get("trajectory",[])
    for field in ("honest_target_mass_ratio","fault_weight","fallback","step_norm"):
        vals=[a[field] for a in trace if a.get(field) is not None]
        row["mean_"+field]=float(np.mean(vals)) if vals else None
    if "individual_local" in obj:
        for field in ("macro_f1","rare_recall","fpr","tpr"):
            row["local_individual_mean_"+field]=float(np.mean([
                a["operating_points"][0]["test"]["flow"][field] for a in obj["individual_local"]]))
    return row


def feature_overlap(train,val,ref,cal,test,store,scaler):
    """Count selected distinct group IDs producing equal float32 model inputs across roles."""
    seen={}; cross=set(); total=0
    for role, pairs in enumerate((train,val,ref,cal,test)):
        ids=np.unique(pairs[:,0])
        z=scaler.transform(store.x[ids]).astype("<f4")
        z[z==0]=0.
        for group,a in zip(ids,z):
            key=a.tobytes()
            if key in seen and seen[key][0]!=role:
                cross.add(key)
            seen.setdefault(key,(role,int(group)))
        total+=len(ids)
    return dict(selected_groups=total,cross_role_model_input_keys=len(cross))


def run_view(view,store,out,profile,synthetic):
    models,methods=matrix(view,synthetic)
    classes=len(store.classes);benign=store.classes.index("benign")
    splits=outer_split(store,seed=HOLDOUT_SEED)
    # Fail early on any invalid client/ref design before training.
    # Synthetic split can differ from the real view and uses prior tested seed.
    if synthetic:
        splits=outer_split(store,seed=202702)
    for seed in profile["seeds"]:
        seed_design(store,splits,seed,profile)
    cal, cw, cc, cp, ca=population_sample(store,splits["calibration"],profile["population_cap"],HOLDOUT_SEED+900)
    test, tw, tc, tp, ta=population_sample(store,splits["test"],profile["population_cap"],HOLDOUT_SEED+901)
    labels_per_group=np.count_nonzero(store.hist[test[:,0]],axis=1)
    gw=1/(labels_per_group*tp);mixed=labels_per_group>1
    holdout=(cal[:,1],cw,test[:,1],tw,gw,mixed)
    write_json(out/"data_audit.json",store.audit)
    write_json(out/"holdout_audit.json",dict(splits={k:dict(sha256=fingerprint(v),
                   **histogram_audit(store.hist[v],store.classes)) for k,v in splits.items()},
                   calibration=ca,test=ta,calibration_hash=fingerprint(cal),test_hash=fingerprint(test)))
    atomic_npz(out/"holdout.npz",**{f"split_{k}":v for k,v in splits.items()},calibration=cal,test=test,
               calibration_weights=cw,test_weights=tw,group_weights=gw,mixed=mixed,
               calibration_pi=cp,test_pi=tp,calibration_counts=cc,test_counts=tc)
    rows=[]
    for seed in profile["seeds"]:
        train,val,rare,target,specs,scaler,audit=seed_design(store,splits,seed,profile)
        folder=out/f"seed_{seed}"
        x,y=tensors(store,train,scaler);validation=tensors(store,val,scaler)
        xc,_=tensors(store,cal,scaler);xt,_=tensors(store,test,scaler)
        audit["model_input_overlap"]=feature_overlap(train,val,np.concatenate([specs[0][3],specs[2][3]]),cal,test,store,scaler)
        write_json(folder/"audit.json",audit)
        atomic_npz(folder/"groups.npz",train=train,validation=val)
        for spec in specs:
            name,pools,holders,ref,faults,fault=spec
            path=folder/name
            write_json(path/"design.json",dict(faults=faults,fault=fault,holders=holders.tolist(),
                client_counts=[np.bincount(y[p].numpy(),minlength=classes).tolist() for p in pools],
                reference_counts=np.bincount(ref[:,1],minlength=classes).tolist()))
            atomic_npz(path/"partition.npz",reference=ref,**{f"client_{i}":p for i,p in enumerate(pools)})
        for kind in (*models,"hgb"):
            if kind=="hgb":
                key=(view,seed,"pooled",kind,"central_hgb")
                obj=create_or_resume(folder/"central_hgb.json",key,lambda:control_cell(
                    kind,"central_hgb",seed,profile,x,y,validation,None,xc,xt,holdout,classes,benign,rare,None))
                rows.append(metric_row(obj));continue
            tune_path=folder/f"tune_{kind}.json"
            if not tune_path.exists():
                write_json(tune_path,tune(kind,x,y,validation,classes,benign,rare,seed,profile))
            lr=read_json(tune_path)["selected"]["lr"]
            key=(view,seed,"pooled",kind,"central_sgd")
            obj=create_or_resume(folder/f"{kind}_central.json",key,lambda:control_cell(
                kind,"central_sgd",seed,profile,x,y,validation,None,xc,xt,holdout,classes,benign,rare,lr))
            rows.append(metric_row(obj))
            for spec in specs:
                name,pools,_,ref,_,_=spec
                path=folder/name
                xr,yr=tensors(store,ref,scaler)
                if name in {"non_iid_clean","concentrated_clean"}:
                    key=(view,seed,name,kind,"local_ensemble")
                    obj=create_or_resume(path/f"{kind}_local.json",key,lambda:control_cell(
                        kind,"local_ensemble",seed,profile,x,y,validation,pools,xc,xt,holdout,classes,benign,rare,lr))
                    rows.append(metric_row(obj))
                for method in methods:
                    key=(view,seed,name,kind,method)
                    obj=create_or_resume(path/f"{kind}_{method}.json",key,lambda:fed_cell(
                        kind,method,seed,profile,spec,x,y,validation,xr,yr,xc,xt,holdout,
                        classes,benign,rare,target,lr))
                    if len(obj["trajectory"])!=profile["rounds"]:
                        raise ValueError("Incomplete trajectory")
                    rows.append(metric_row(obj))
    frame=pd.DataFrame(rows)
    expected=len(profile["seeds"])*(len(models)*len(methods)*len(SCENARIOS)+3*len(models)+1)
    if len(frame)!=expected or frame.duplicated(["view","seed","scenario","model","method"]).any():
        raise ArithmeticError("Incomplete locked view")
    return frame


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv-dir",type=Path);source.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--cache",type=Path,default=Path("data/cache/v07"))
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if run_git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Commit tracked changes before training")
    profile=SMOKE if a.synthetic else PROFILE
    paths=[] if a.synthetic else source_files(a.csv_dir)
    if not a.synthetic:
        validate_headers(paths, identify_layout(paths))
    source={"dataset":"synthetic"} if a.synthetic else fingerprint_source(paths)
    layouts=VIEWS if a.synthetic else layout_views(source["layout"])
    views=["rich"] if a.synthetic else list(layouts)
    manifest=dict(version=VERSION,commit=commit(),profile=profile,synthetic=a.synthetic,
        source=source,views=views,feature_schemas={v:list(layouts[v]) for v in views},
        methods={v:list(matrix(v,a.synthetic)[1]) for v in views},
        models={v:list(matrix(v,a.synthetic)[0]) for v in views},
        holdout_seed=202702 if a.synthetic else HOLDOUT_SEED,
        packages={p:version(p) for p in ("numpy","pandas","scikit-learn","torch","pennylane","autoray")},
        python=platform.python_version(),platform=platform.platform(),device="cpu",
        optimizer="vanilla SGD",lr_grid=list(LR_GRID),gate=GATE,publication_eligible=False)
    out=a.out.resolve()
    if out.exists():
        if not a.resume or read_json(out/"manifest.json")!=manifest:
            raise ValueError("Output exists or manifest changed; resume requires exact configuration")
        if (out/"sha256.json").exists():
            verify(out);print("Sealed campaign already complete");return
    else:
        if a.resume: raise ValueError("Missing resume run")
        write_json(out/"manifest.json",manifest)
    write_json(out/"quantum_parity.json",parity_report())
    frames=[]
    # Qualify both views before any model sees a test outcome.
    for view in views:
        store=synthetic_store() if a.synthetic else load_store(paths,source,view,a.cache)
        splits=outer_split(store,seed=manifest["holdout_seed"])
        for seed in profile["seeds"]:
            seed_design(store,splits,seed,profile)
        del store,splits
    for view in views:
        store=synthetic_store() if a.synthetic else load_store(paths,source,view,a.cache)
        frames.append(run_view(view,store,out/view,profile,a.synthetic));del store
    frame=pd.concat(frames,ignore_index=True)
    frame.to_csv(out/"metrics.csv",index=False,lineterminator="\n")
    write_json(out/"completion.json",dict(cells=len(frame),federated_cells=int(frame.method.isin(METHODS).sum()),
        federated_rounds=int(frame.method.isin(METHODS).sum())*profile["rounds"],synthetic=a.synthetic,
        publication_eligible=False))
    seal(out);verify(out)
    print("SEALED",out,flush=True)


if __name__=="__main__":
    main()

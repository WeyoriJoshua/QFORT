"""One-command development benchmark; resume at completed experiment boundaries."""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, recall_score
from torch import nn

from qfort.data import REGISTRY, verified_path
from qfort.partition import FEATURES
from qfort.run import synthetic, snapshot, commit
from . import VERSION
from .aggregation import evidence, select
from .data import group_table, split_groups, client_pools, kci
from .io import write_json, read_json, seal, verify
from .model import Model, parity_report

PROFILES={
    "smoke":dict(seeds=[17],clients=4,rounds=2,epochs=1,central_epochs=2,
                 caps=dict(train=100,validation=40,reference=40,test=40)),
    "development":dict(seeds=[17,29,43],clients=10,rounds=25,epochs=1,central_epochs=20,
                 caps=dict(train=1200,validation=300,reference=300,test=300))
}
KINDS=("mlp","periodic","quantum","quantum_noent")
METHODS=("fedavg","fedprox","median","trimmed","reference","circular","easa","easa_euclidean")


def run_git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def make_model(dim,classes,kind,seed,device,qubits=4,depth=2):
    torch.manual_seed(seed)
    return Model(dim,classes,kind,qubits,depth).to(device)


def predict(model,x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(t) for t in x.split(256)])


def ce(model,x,y):
    return nn.functional.cross_entropy(predict(model,x),y,reduction="none").detach().cpu().numpy()


def metrics(logits,y,rare,classes):
    p=logits.argmax(1).detach().cpu().numpy()
    t=y.detach().cpu().numpy()
    labels=list(range(classes))
    matrix=confusion_matrix(t,p,labels=labels)
    recall=recall_score(t,p,labels=labels,average=None,zero_division=0)
    prob=logits.detach().cpu().softmax(1).numpy()
    return dict(macro_f1=float(f1_score(t,p,labels=labels,average="macro",zero_division=0)),
                mcc=float(matthews_corrcoef(t,p)),rare_recall=float(np.mean(recall[rare])),
                balanced_accuracy=float(np.mean(recall)),per_class_recall=recall.tolist(),
                class_support=matrix.sum(1).tolist(),confusion=matrix.tolist(),
                nll=float(nn.functional.cross_entropy(logits,y)),
                brier=float(np.mean(np.sum((prob-np.eye(classes)[t])**2,axis=1))))


def class_weights(y,classes,objective):
    counts=torch.bincount(y,minlength=classes).float()
    if objective=="standard":
        return torch.ones_like(counts)
    w=counts.clamp(min=1).rsqrt()
    return w/w.mean()


def fit(model,x,y,ids,seed,lr,epochs,w,prox=0.):
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    anchor=[p.detach().clone() for p in model.parameters()] if prox else []
    ids=torch.as_tensor(ids,dtype=torch.long)
    for _ in range(epochs):
        model.train()
        for batch in ids[torch.randperm(len(ids),generator=gen)].split(128):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x[batch]),y[batch],weight=w)
            if prox:
                loss=loss+prox/2*sum((p-a).square().sum() for p,a in zip(model.parameters(),anchor))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
    return snapshot(model)


def tune(kind,x,y,rare,classes,seed,profile,device,q=4,d=2):
    """Fixed candidate grid selected by validation macro F1, no test access."""
    trials=[]
    best=None
    for lr in (.003,.01):
        for objective in ("standard","sqrt_inverse"):
            model=make_model(x["train"].shape[1],classes,kind,seed,device,q,d)
            weights=class_weights(y["train"],classes,objective)
            fit(model,x["train"],y["train"],np.arange(len(y["train"])),seed+111,
                lr,profile["central_epochs"],weights)
            result=metrics(predict(model,x["validation"]),y["validation"],rare,classes)
            item=dict(lr=lr,objective=objective,validation=result)
            trials.append(item)
            key=result["macro_f1"]
            if best is None or key>best[0]:
                best=(key,item,snapshot(model))
    return best[1],best[2],trials


def unique_rows(ids):
    return np.sort(np.unique(ids,return_index=True)[1])


def matched_reference(groups,y,target,seed):
    """Equal unique-group budget: remove target vs drop same number of non-target groups."""
    full=unique_rows(groups)
    rng=np.random.default_rng(seed)
    target_ids=full[y[full]==target]
    other=full[y[full]!=target]
    removable=[]
    for c in np.unique(y[other]):
        ids=rng.permutation(other[y[other]==c])
        removable.extend(ids[3:].tolist())
    if len(removable)<len(target_ids):
        raise ValueError("Insufficient non-target reference groups for matched budget")
    dropped=rng.choice(removable,size=len(target_ids),replace=False)
    complete=np.setdiff1d(full,dropped)
    assert len(complete)==len(other)
    return complete,other


def plan(seed,profile,groups,y,rare):
    n=profile["clients"]
    target=rare[0]
    # Same clients and samples throughout paired evidence/fault comparisons.
    iid,hi=client_pools(groups,y,n,math.inf,target,n,seed+10)
    non,hj=client_pools(groups,y,n,.5,target,n,seed+11)
    concentrated,hk=client_pools(groups,y,n,.5,target,2,seed+11)
    for a,b in zip(non,concentrated):
        if not np.array_equal(a[y[a]!=target],b[y[b]!=target]):
            raise AssertionError("Non-target allocation changed")
    faults=sorted(np.random.default_rng(seed+30).choice(n,max(1,n//5),replace=False).tolist())
    specs=[("iid_clean",iid,hi,False,"none",[]),
           ("non_iid_clean",non,hj,False,"none",[]),
           ("concentrated_clean",concentrated,hk,False,"none",[]),
           ("concentrated_missing",concentrated,hk,True,"none",[]),
           ("stale_full",concentrated,hk,False,"stale",faults),
           ("stale_missing",concentrated,hk,True,"stale",faults),
           ("reverse_full",concentrated,hk,False,"reverse",faults),
           ("reverse_missing",concentrated,hk,True,"reverse",faults)]
    if profile["rounds"]==2:
        specs=[specs[i] for i in (2,3,4,5)]
    return specs


def transform(state):
    out={k:v.clone() for k,v in state.items()}
    if "theta" in out:
        out["theta"].view(-1)[0]+=2*math.pi
    return out


def evidence_for(model,states,base,x,y,classes):
    model.load_state_dict(base)
    loss=ce(model,x,y)
    labels=y.cpu().numpy()
    result=[]
    for state in states:
        model.load_state_dict(state)
        result.append(evidence(loss-ce(model,x,y),labels,classes))
    return result


def decision_metrics(decisions,weights,faults,holders):
    n=len(decisions)
    honest=[k for k in range(n) if k not in faults]
    minority=[k for k in honest if k in holders]
    rate=lambda indices,label: float(np.mean([decisions[k]==label for k in indices])) if indices else None
    if all(d=="unscored" for d in decisions):
        return dict(honest_reject=None,minority_reject=None,fault_accept=None,fault_defer=None,
                    fault_influence=float(weights[faults].sum()) if weights is not None else None)
    return dict(honest_reject=rate(honest,"reject"),minority_reject=rate(minority,"reject"),
                fault_accept=rate(faults,"accept"),fault_defer=rate(faults,"defer"),
                fault_influence=float(weights[faults].sum()) if weights is not None else None)


def round_diagnostics(model,states,base,counts,ev,method,updated,weights,decisions,xr,yr,classes):
    model.load_state_dict(updated)
    p=predict(model,xr)
    if "theta" not in base:
        return {}
    alternate=list(states)
    alternate[0]=transform(states[0])
    # Recompute evidence, rather than reusing the original trust weights.
    ev2=evidence_for(model,alternate,base,xr,yr,classes)
    other,w2,d2,_=select(alternate,base,counts,ev2,method)
    model.load_state_dict(other)
    diff=float((predict(model,xr)-p).abs().max())
    return dict(max_logit_delta=diff,decision_changes=sum(a!=b for a,b in zip(decisions,d2)),
                max_weight_delta=float(np.max(np.abs(weights-w2))) if weights is not None else None,
                max_evidence_delta=max(abs(a["mean"]-b["mean"]) for a,b in zip(ev,ev2)))


def counterfactual(model,states,base,counts,holders,faults,xv,yv,target):
    """Offline matched one-round removal diagnostic; no private labels in aggregator."""
    honest=[k for k in range(len(states)) if k not in faults]
    h=[k for k in honest if k in holders]
    others=[k for k in honest if k not in holders]
    if not h or not others:
        return None
    # Choose a single pair closest in sample count. This controls number removed,
    # not all possible covariates; report residual count mismatch.
    a,b=min(((i,j) for i in h for j in others),key=lambda ij:(abs(counts[ij[0]]-counts[ij[1]]),ij))
    scores={}
    for name,remove in [("all",None),("holder",a),("nonholder",b)]:
        keep=[k for k in honest if k!=remove]
        if not keep:
            return None
        state,_,_,_=select([states[k] for k in keep],base,[counts[k] for k in keep],[],"fedavg")
        model.load_state_dict(state)
        losses=ce(model,xv,yv)
        scores[name]=float(losses[yv.cpu().numpy()==target].mean())
    return dict(holder=a,nonholder=b,count_difference=abs(counts[a]-counts[b]),
                rare_loss_change_holder=scores["holder"]-scores["all"],
                rare_loss_change_nonholder=scores["nonholder"]-scores["all"])


def federated(kind,method,x,y,rare,seed,profile,spec,ref_ids,tuned,device,classes):
    name,pools,holders,missing,fault,faults=spec
    model=make_model(x["train"].shape[1],classes,kind,seed,device)
    base=snapshot(model)
    w=class_weights(y["train"],classes,tuned["objective"])
    counts=[len(p) for p in pools]
    xr,yr=x["reference"][ref_ids],y["reference"][ref_ids]
    trace=[]
    best=None
    start=time.perf_counter()
    for rnd in range(profile["rounds"]):
        states=[]
        for k,ids in enumerate(pools):
            model.load_state_dict(base)
            local=fit(model,x["train"],y["train"],ids,seed+1009*rnd+k,
                      tuned["lr"],profile["epochs"],w,.01 if method=="fedprox" else 0.)
            if k in faults:
                if fault=="stale":
                    local={key:v.clone() for key,v in base.items()}
                elif fault=="reverse":
                    local={key:2*base[key]-v for key,v in local.items()}
            states.append(local)
        ev=evidence_for(model,states,base,xr,yr,classes)
        agg="fedavg" if method=="fedprox" else method
        updated,weights,decisions,fallback=select(states,base,counts,ev,agg)
        record=dict(round=rnd+1,fallback=fallback,**decision_metrics(decisions,weights,faults,holders))
        if weights is not None:
            # Row-share weighted support proxy, explicitly not learned knowledge.
            target=rare[0]
            class_counts=np.array([int((y["train"][p]==target).sum()) for p in pools],dtype=float)
            shares=class_counts/class_counts.sum()
            honest=np.array([k not in faults for k in range(len(pools))])
            baseline=np.array(counts,dtype=float)*honest
            baseline=baseline/baseline.sum()
            denom=float(np.dot(baseline,shares))
            record["support_suppression"]=1-float(np.dot(weights*honest,shares))/denom if denom else None
        if rnd in {0,profile["rounds"]-1}:
            record["representation"]=round_diagnostics(model,states,base,counts,ev,agg,updated,weights,decisions,xr,yr,classes)
            record["counterfactual"]=counterfactual(model,states,base,counts,holders,faults,x["validation"],y["validation"],rare[0])
            record["client_evidence"]=[dict(client=k,decision=decisions[k],weight=float(weights[k]) if weights is not None else None,**e) for k,e in enumerate(ev)]
        base=updated
        model.load_state_dict(base)
        val=metrics(predict(model,x["validation"]),y["validation"],rare,classes)
        record["validation_macro_f1"]=val["macro_f1"]
        record["validation_rare_recall"]=val["rare_recall"]
        record["validation_nll"]=val["nll"]
        if best is None or val["macro_f1"]>best[0]:
            best=(val["macro_f1"],rnd+1,{k:v.clone() for k,v in base.items()},val)
        trace.append(record)
    model.load_state_dict(best[2])
    result=metrics(predict(model,x["test"]),y["test"],rare,classes)
    result.update(dict(seed=seed,scenario=name,model=kind,method=method,selected_round=best[1],
                       validation_macro_f1=best[0],validation_rare_recall=best[3]["rare_recall"],
                       seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()),
                       concentration=kci(pools,y["train"].cpu().numpy(),rare[0]),
                       reference_groups=len(ref_ids),fault_type=fault))
    return dict(result=result,trajectory=trace)


def local_baseline(kind,x,y,rare,seed,profile,pools,tuned,device,classes):
    # Report each local model on the same development evaluation population;
    # this is not client-specific deployment fairness.
    rows=[]
    for k,p in enumerate(pools):
        model=make_model(x["train"].shape[1],classes,kind,seed,device)
        fit(model,x["train"],y["train"],p,seed+k,tuned["lr"],profile["rounds"]*profile["epochs"],
            class_weights(y["train"],classes,tuned["objective"]))
        rows.append(metrics(predict(model,x["test"]),y["test"],rare,classes))
    return rows


def atomic_npz(path,**arrays):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    profile=PROFILES[args.profile]
    device=torch.device("cpu")
    out=Path(args.out).resolve()
    if args.synthetic:
        frame=synthetic(2026)
        source={"dataset":"synthetic"}
    else:
        path,source=verified_path(args.dataset)
        frame=pd.read_csv(path,usecols=FEATURES+["Attack","Label"])
    table,raw_audit=group_table(frame)
    del frame
    try:
        dirty=bool(run_git("status","--porcelain","--untracked-files=no"))
        if dirty:
            raise ValueError("Tracked working tree is dirty; commit code changes first")
        revision=commit()
    except (OSError,subprocess.CalledProcessError):
        revision="unknown"
    source.pop("direct_url",None)
    manifest=dict(version=VERSION,commit=revision,source=source,profile=args.profile,configuration=profile,
                  python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                  device=str(device),models=list(KINDS),methods=list(METHODS),publication_eligible=False)
    if out.exists():
        if not args.resume:
            raise FileExistsError("Use --resume only for an existing matching run")
        if read_json(out/"manifest.json")!=manifest:
            raise ValueError("Resume manifest mismatch")
        if (out/"sha256.json").exists():
            verify(out)
            print("Already completed and verified")
            return
    else:
        out.mkdir(parents=True)
        write_json(out/"manifest.json",manifest)
    write_json(out/"data_audit.json",raw_audit)
    write_json(out/"quantum_parity.json",parity_report())
    # Exact observation collision: identical stale/no-step payload, different latent
    # client role. Demonstrates intent ambiguity, not harmful-update equivalence.
    z={"update":[0.,0.],"count":10,"history":[0.,0.],"reference_utility":0.}
    write_json(out/"identifiability_control.json",dict(honest_observation=z,compromised_observation=z,
               equal_prior_min_error=.5,interpretation="Identical constructed observation; latent role only; no inferred harm"))
    expected=[]
    for seed in profile["seeds"]:
        arrays,labels,groups,rare,audit=split_groups(table,seed,profile["caps"])
        x={k:torch.from_numpy(v).to(device) for k,v in arrays.items()}
        y={k:torch.from_numpy(v).to(device) for k,v in labels.items()}
        classes=len(audit["classes"])
        folder=out/f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        write_json(folder/"audit.json",audit)
        atomic_npz(folder/"groups.npz",**groups)
        complete,missing=matched_reference(groups["reference"],labels["reference"],rare[0],seed+40)
        scenarios=plan(seed,profile,groups["train"],labels["train"],rare)
        # Strong conventional centralized controls on the same sampled rows.
        for name,est in [
            ("logistic",LogisticRegression(max_iter=500,class_weight="balanced",random_state=seed)),
            ("random_forest",RandomForestClassifier(n_estimators=120,min_samples_leaf=2,class_weight="balanced",random_state=seed,n_jobs=1)),
            ("hist_gradient_boost",HistGradientBoostingClassifier(max_iter=100,random_state=seed,class_weight="balanced"))
        ]:
            est.fit(arrays["train"],labels["train"])
            pred=est.predict_proba(arrays["test"])
            result=metrics(torch.from_numpy(np.log(np.clip(pred,1e-12,1))),y["test"],rare,classes)
            write_json(folder/f"central_{name}.json",dict(test=result,selection="fixed development baseline"))
        for kind in KINDS:
            # Tuning replay is deterministic; central artifacts are regenerated on
            # interrupted runs (federated experiments are skipped when sealed).
            tuned,state,trials=tune(kind,x,y,rare,classes,seed,profile,device)
            model=make_model(x["train"].shape[1],classes,kind,seed,device)
            model.load_state_dict(state)
            central=metrics(predict(model,x["test"]),y["test"],rare,classes)
            write_json(folder/f"central_{kind}.json",dict(selected=tuned,trials=trials,test=central,
                       learnability_flag=bool(tuned["validation"]["per_class_recall"][rare[0]]>0)))
            local=local_baseline(kind,x,y,rare,seed,profile,scenarios[0][1],tuned,device,classes)
            write_json(folder/f"local_{kind}.json",local)
            for spec in scenarios:
                name,pools,holders,is_missing,fault,faults=spec
                ref_ids=missing if is_missing else complete
                cell=folder/name
                cell.mkdir(exist_ok=True)
                write_json(cell/"design.json",dict(faults=faults,holders=holders.tolist(),fault=fault,
                      missing=is_missing,reference_count=len(ref_ids),reference_support=np.bincount(labels["reference"][ref_ids],minlength=classes).tolist(),
                      client_class_counts=[np.bincount(labels["train"][p],minlength=classes).tolist() for p in pools],
                      concentration=kci(pools,labels["train"],rare[0])))
                atomic_npz(cell/"partition.npz",reference=ref_ids,**{f"client_{k}":p for k,p in enumerate(pools)})
                for method in METHODS:
                    if kind=="mlp" and method in {"circular","easa_euclidean"}:
                        continue
                    if kind=="quantum_noent" and method not in {"fedavg","easa"}:
                        continue
                    if args.profile=="smoke" and method not in {"fedavg","circular","easa"}:
                        continue
                    dest=cell/f"{kind}_{method}.json"
                    expected.append(dest)
                    if dest.exists():
                        previous=read_json(dest)
                        identity=previous["result"]
                        if (identity["seed"],identity["scenario"],identity["model"],identity["method"])!=(seed,name,kind,method):
                            raise ValueError("Checkpoint identity mismatch")
                        if len(previous["trajectory"])!=profile["rounds"]:
                            raise ValueError("Incomplete checkpoint")
                        continue
                    result=federated(kind,method,x,y,rare,seed,profile,spec,ref_ids,tuned,device,classes)
                    write_json(dest,result)
                    print(json.dumps({k:v for k,v in result["result"].items() if k not in {"confusion","per_class_recall","class_support"}},allow_nan=False),flush=True)
        # Limited central circuit sensitivity, not a validation-selected quantum optimum.
        if args.profile=="development":
            for q,d in [(2,1),(4,1),(4,3),(6,2),(8,1)]:
                tuned,_,_=tune("quantum",x,y,rare,classes,seed,profile,device,q,d)
                write_json(folder/f"screen_q{q}_d{d}.json",tuned)
    rows=[read_json(p)["result"] for p in expected]
    frame=pd.DataFrame(rows)
    expected_count=576 if args.profile=="development" else 40
    if len(frame)!=expected_count:
        raise AssertionError(f"Expected {expected_count} runs, got {len(frame)}")
    if frame.duplicated(["seed","scenario","model","method"]).any():
        raise AssertionError("Duplicate experimental identifiers")
    frame.to_csv(out/"metrics.csv",index=False,lineterminator="\n",encoding="utf-8")
    grouped=frame.groupby(["model","method"],sort=True).agg(
        runs=("macro_f1","size"),mean_macro_f1=("macro_f1","mean"),mean_mcc=("mcc","mean"),
        mean_rare_recall=("rare_recall","mean"),mean_seconds=("seconds","mean")).reset_index()
    grouped.to_csv(out/"summary.csv",index=False,lineterminator="\n",encoding="utf-8")
    seal(out)
    verify(out)
    print(f"COMPLETE: {len(rows)} verified development experiments at {out}")


def main():
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic",action="store_true")
    source.add_argument("--dataset",choices=REGISTRY)
    p.add_argument("--profile",choices=PROFILES,default="development")
    p.add_argument("--out",required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.synthetic!=(args.profile=="smoke"):
        p.error("Synthetic source is reserved for smoke profile")
    run(args)


if __name__=="__main__":
    main()

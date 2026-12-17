"""Consolidated v0.3 development campaign; no v0.2 reruns for NF-UNSW."""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from qfort.data import REGISTRY, verified_path
from qfort.partition import FEATURES
from qfort.run import synthetic, snapshot, commit
from qfort.v02.data import group_table, split_groups, kci
from qfort.v02.io import write_json, read_json, seal, verify, digest
from qfort.v02.model import parity_report
from qfort.v02.runner import (PROFILES, KINDS, run_git, make_model, predict,
    ce, metrics, class_weights, fit, tune, matched_reference, plan,
    atomic_npz, federated as legacy_federated)
from . import VERSION
from .aggregation import Config, METHODS, evidence, aggregate, wrap

BASELINE = Path("published_results/v02_nf_unsw_v2_20261216_214912_871")
BASE_REVISION = "4010cb37501b2248064cfe9f6c320a25c0a50b26"
NEW_METHODS = {k: tuple(m for m in METHODS if not
                       (k == "mlp" and m == "qfort_euclidean")) for k in KINDS}
LEGACY_METHODS = {
    "mlp": ("fedavg", "fedprox", "median", "trimmed", "reference", "easa"),
    "periodic": ("fedavg", "fedprox", "median", "trimmed", "reference",
                 "circular", "easa", "easa_euclidean"),
    "quantum": ("fedavg", "fedprox", "median", "trimmed", "reference",
                "circular", "easa", "easa_euclidean"),
    "quantum_noent": ("fedavg", "easa"),
}


def flatten(states, base):
    """Flatten state deltas in stable state-dict order; mark only periodic angles."""
    mask = np.concatenate([np.full(v.numel(), k == "theta", dtype=bool)
                           for k, v in base.items()])
    updates = np.stack([np.concatenate([
        (s[k].double()-v.double()).reshape(-1).numpy()
        for k, v in base.items()]) for s in states])
    return updates, mask


def rebuild(base, step, geometry):
    out, offset = {}, 0
    for k, value in base.items():
        part = step[offset:offset+value.numel()].reshape(tuple(value.shape))
        array = value.double().numpy() + part
        if geometry and k == "theta":
            array = wrap(array)
        out[k] = torch.as_tensor(array, dtype=value.dtype).clone()
        offset += value.numel()
    if offset != len(step):
        raise ValueError("State vector mismatch")
    return out


def score_states(model, states, base, xr, yr, classes, cfg):
    model.load_state_dict(base)
    old = ce(model, xr, yr)
    result = []
    for state in states:
        model.load_state_dict(state)
        result.append(evidence(old-ce(model, xr, yr), yr.numpy(), classes, cfg))
    return result


def aggregate_states(states, base, ev, method, cfg):
    updates, mask = flatten(states, base)
    step, record = aggregate(updates, mask, ev, method, cfg)
    return rebuild(base, step, method != "qfort_euclidean"), record


def representation(model, states, base, ev, xr, yr, updated, log, method, classes, cfg):
    if "theta" not in base:
        return None
    alternate = [{k:v.clone() for k,v in s.items()} for s in states]
    alternate[0]["theta"].view(-1)[0] += 2*math.pi
    other_ev = score_states(model, alternate, base, xr, yr, classes, cfg)
    other, other_log = aggregate_states(alternate, base, other_ev, method, cfg)
    model.load_state_dict(updated)
    logits = predict(model, xr)
    model.load_state_dict(other)
    return dict(max_logit_delta=float((predict(model,xr)-logits).abs().max()),
                max_weight_delta=float(np.max(np.abs(np.array(log["weights"])-
                                                       np.array(other_log["weights"])))),
                fallback_changed=log["fallback"] != other_log["fallback"])


def population_test(table, seed, audit):
    """Full consistent held-out feature groups with original row multiplicity.

    Reconstruct the v0.2 stratified split; guard against implementation drift.
    No natural-prevalence claims for excluded contradictory feature groups.
    """
    labels = pd.Categorical(table.target, categories=audit["classes"]).codes
    ids = np.arange(len(table))
    _, rest = train_test_split(ids,test_size=.45,stratify=labels,random_state=seed)
    _, rest = train_test_split(rest,test_size=2/3,stratify=labels[rest],random_state=seed+1)
    _, test = train_test_split(rest,test_size=.5,stratify=labels[rest],random_state=seed+2)
    test = np.sort(test)
    if hashlib.sha256(test.astype("<i8").tobytes()).hexdigest()!=audit["group_split_sha256"]["test"]:
        raise ValueError("Population holdout fingerprint mismatch")
    raw = table.iloc[test][FEATURES].to_numpy(dtype=np.float64)
    z = (raw-np.array(audit["scaler_mean"]))/np.array(audit["scaler_scale"])
    return torch.from_numpy(z.astype(np.float32)), labels[test].astype(int), table.iloc[test]["count"].to_numpy(dtype=np.int64)


def weighted_metrics(logits, labels, counts, rare, classes, benign):
    p = logits.argmax(1).numpy()
    matrix = np.zeros((classes,classes), dtype=np.int64)
    np.add.at(matrix, (labels,p), counts)
    a = matrix.astype(np.float64)
    tp, support, predicted = np.diag(a), a.sum(1), a.sum(0)
    recall = np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f1 = np.divide(2*tp,support+predicted,out=np.zeros_like(tp),where=(support+predicted)>0)
    n = a.sum()
    denom = math.sqrt(max(0.,(n*n-float(predicted@predicted))*(n*n-float(support@support))))
    mcc = (n*tp.sum()-support@predicted)/denom if denom else 0.
    attack = np.arange(classes)!=benign
    fpr = 1-recall[benign]
    tpr = 1-a[attack,benign].sum()/support[attack].sum()
    logp = torch.log_softmax(logits.double(),1).numpy()
    prob = np.exp(logp)
    nll = -logp[np.arange(len(labels)),labels]
    brier = np.sum((prob-np.eye(classes)[labels])**2,axis=1)
    return dict(macro_f1=float(f1.mean()), mcc=float(mcc), rare_recall=float(recall[rare].mean()),
                balanced_accuracy=float(recall.mean()), binary_fpr=float(fpr), binary_tpr=float(tpr),
                nll=float(np.average(nll,weights=counts)), brier=float(np.average(brier,weights=counts)),
                class_support=matrix.sum(1).tolist(), per_class_recall=recall.tolist(),
                confusion=matrix.tolist(), population_rows=int(counts.sum()), groups=len(labels))


def run_new(kind, method, x, y, rare, seed, profile, spec, ref_ids, tuned,
            device, classes, pop, benign, cfg):
    name,pools,holders,missing,fault,faults = spec
    model=make_model(x["train"].shape[1],classes,kind,seed,device)
    base=snapshot(model)
    # Simulation-wide training-only weights match v0.2; not a privacy protocol.
    objective=class_weights(y["train"],classes,tuned["objective"])
    xr,yr=x["reference"][ref_ids],y["reference"][ref_ids]
    counts=np.array([len(p) for p in pools])
    honest=np.array([k not in faults for k in range(len(pools))])
    target_counts=np.array([int((y["train"][p]==rare[0]).sum()) for p in pools],dtype=float)
    shares=target_counts/target_counts.sum()
    baseline=counts*honest; baseline=baseline/baseline.sum()
    denom=float(baseline@shares)
    trace=[]; best=None; start=time.perf_counter()
    for rnd in range(profile["rounds"]):
        states=[]
        for k,ids in enumerate(pools):
            model.load_state_dict(base)
            state=fit(model,x["train"],y["train"],ids,seed+1009*rnd+k,
                      tuned["lr"],profile["epochs"],objective)
            if k in faults:
                if fault=="stale":
                    state={key:v.clone() for key,v in base.items()}
                elif fault=="reverse":
                    state={key:2*base[key]-v for key,v in state.items()}
            states.append(state)
        ev=score_states(model,states,base,xr,yr,classes,cfg)
        updated,log=aggregate_states(states,base,ev,method,cfg)
        w=np.array(log["weights"]); scales=np.array(log["clip_scales"])
        terms=np.array(log["contribution_norms"])
        record=dict(round=rnd+1, **log,
                    fault_weight=float(w[~honest].sum()),
                    fault_direct_norm=float(terms[~honest].sum()),
                    support_suppression=1-float((w*scales*honest)@shares)/denom if denom else None,
                    coverage=float(np.mean([e["coverage"] for e in ev])),
                    honest_holder_weight=float(w[honest & np.isin(np.arange(len(w)),holders)].sum()))
        if rnd in {0,profile["rounds"]-1}:
            record["client_evidence"]=ev
            record["representation"]=representation(model,states,base,ev,xr,yr,
                updated,log,method,classes,cfg)
        base=updated
        model.load_state_dict(base)
        val=metrics(predict(model,x["validation"]),y["validation"],rare,classes)
        record.update(validation_macro_f1=val["macro_f1"], validation_rare_recall=val["rare_recall"],
                      validation_nll=val["nll"])
        trace.append(record)
        if best is None or val["macro_f1"]>best[0]:
            best=(val["macro_f1"],rnd+1,snapshot(model),val)
    model.load_state_dict(best[2])
    r=metrics(predict(model,x["test"]),y["test"],rare,classes)
    natural=weighted_metrics(predict(model,pop[0]),pop[1],pop[2],rare,classes,benign)
    r.update(seed=seed,scenario=name,model=kind,method=method,
             selected_round=best[1],validation_macro_f1=best[0],
             validation_rare_recall=best[3]["rare_recall"],seconds=time.perf_counter()-start,
             parameters=sum(p.numel() for p in model.parameters()),
             concentration=kci(pools,y["train"].numpy(),rare[0]), reference_groups=len(ref_ids),
             fault_type=fault, origin="v03_new",
             zero_step_rate=float(np.mean([t["zero_step"] for t in trace])),
             fallback_rate=float(np.mean([t["fallback"] for t in trace])),
             mean_support_suppression=float(np.mean([t["support_suppression"] for t in trace if t["support_suppression"] is not None])) if denom else None,
             mean_fault_direct_norm=float(np.mean([t["fault_direct_norm"] for t in trace])),
             mean_max_weight=float(np.mean([t["max_weight"] for t in trace])),
             mean_effective_clients=float(np.mean([t["effective_clients"] for t in trace])),
             mean_clip_fraction=float(np.mean([t["clip_fraction"] for t in trace])),
             max_representation_delta=max([t["representation"]["max_logit_delta"] for t in trace if t.get("representation")] or [0.0]) if kind!="mlp" else None,
             population_macro_f1=natural["macro_f1"], population_mcc=natural["mcc"],
             population_rare_recall=natural["rare_recall"], population_fpr=natural["binary_fpr"],
             population_tpr=natural["binary_tpr"])
    return dict(result=r, trajectory=trace, population_test=natural)


def checked_baseline(path,source,profile):
    verify(path)
    manifest=read_json(path/"manifest.json")
    if (manifest["version"],manifest["commit"],manifest["profile"])!=("0.2.0",BASE_REVISION,"development"):
        raise ValueError("Unexpected v0.2 baseline provenance")
    if manifest["configuration"]!=profile or manifest["source"]["observed_sha256"]!=source["observed_sha256"]:
        raise ValueError("Baseline data/configuration differs")
    return dict(directory=str(path.name), commit=manifest["commit"], sha256=digest(path/"sha256.json"))


def scenario_design(spec,ref,labels,classes,rare):
    name,pools,holders,missing,fault,faults=spec
    return dict(faults=faults,holders=holders.tolist(),fault=fault,missing=missing,
                reference_count=len(ref),
                reference_support=np.bincount(labels["reference"][ref],minlength=classes).tolist(),
                client_class_counts=[np.bincount(labels["train"][p],minlength=classes).tolist() for p in pools],
                concentration=kci(pools,labels["train"],rare[0]))


def checkpoint(path, key, rounds, run):
    if path.exists():
        value=read_json(path)
        r=value["result"]
        if (r["seed"],r["scenario"],r["model"],r["method"])!=key or len(value["trajectory"])!=rounds:
            raise ValueError(f"Invalid checkpoint: {path}")
    else:
        value=run()
        write_json(path,value)
        print(json.dumps({k:v for k,v in value["result"].items()
                          if k not in {"confusion","per_class_recall","class_support"}},
                         allow_nan=False),flush=True)
    return value["result"]


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device=torch.device("cpu")
    cfg=Config(); profile=PROFILES[args.profile]
    out=Path(args.out).resolve()
    if args.synthetic:
        table,raw=group_table(synthetic(2026)); source={"dataset":"synthetic"}
    else:
        path,source=verified_path(args.dataset)
        source=dict(source); source.pop("direct_url",None)
        table,raw=group_table(pd.read_csv(path,usecols=FEATURES+["Attack","Label"]))
    reuse=(args.dataset=="nf_unsw_v2")
    baseline=Path(args.baseline)
    provenance=checked_baseline(baseline,source,profile) if reuse else None
    if run_git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Commit tracked code changes before benchmarking")
    manifest=dict(version=VERSION,commit=commit(),profile=args.profile,
                  configuration=profile,aggregation=asdict(cfg),source=source,
                  baseline=provenance,python=platform.python_version(),torch=torch.__version__,
                  numpy=np.__version__,models=list(KINDS),new_methods=NEW_METHODS,
                  publication_eligible=False,device=str(device))
    # Normalize tuples to JSON-compatible lists so resume equality is exact.
    manifest=json.loads(json.dumps(manifest))
    if out.exists():
        if not args.resume or read_json(out/"manifest.json")!=manifest:
            raise ValueError("Existing output or resume manifest mismatch")
        if (out/"sha256.json").exists():
            verify(out); print("Already completed and verified"); return
    else:
        out.mkdir(parents=True);write_json(out/"manifest.json",manifest)
    write_json(out/"data_audit.json",raw)
    write_json(out/"quantum_parity.json",parity_report())
    rows=[]; inherited=[]; expected=0
    for seed in profile["seeds"]:
        arrays,labels,groups,rare,audit=split_groups(table,seed,profile["caps"])
        classes=len(audit["classes"])
        folder=out/f"seed_{seed}"; old=baseline/f"seed_{seed}"
        if reuse:
            before=read_json(old/"audit.json")
            if before!=audit:
                raise ValueError("v0.2 split/scaler/label fingerprint mismatch")
        write_json(folder/"audit.json",audit);atomic_npz(folder/"groups.npz",**groups)
        x={k:torch.from_numpy(v) for k,v in arrays.items()}
        y={k:torch.from_numpy(v) for k,v in labels.items()}
        pop=population_test(table,seed,audit)
        benign=audit["classes"].index("benign")
        complete,missing=matched_reference(groups["reference"],labels["reference"],rare[0],seed+40)
        specs=plan(seed,profile,groups["train"],labels["train"],rare)
        for kind in KINDS:
            if reuse:
                selected=read_json(old/f"central_{kind}.json")["selected"]
            else:
                selected,_,trials=tune(kind,x,y,rare,classes,seed,profile,device)
                write_json(folder/f"tuning_{kind}.json",dict(selected=selected,trials=trials))
            for spec in specs:
                name,pools,holders,is_missing,fault,faults=spec
                ref=missing if is_missing else complete
                cell=folder/name
                design=scenario_design(spec,ref,labels,classes,rare)
                if reuse and read_json(old/name/"design.json")!=design:
                    raise ValueError(f"v0.2 matched design differs: {seed}/{name}")
                write_json(cell/"design.json",design)
                atomic_npz(cell/"partition.npz",reference=ref,**{f"client_{k}":p for k,p in enumerate(pools)})
                legacy=LEGACY_METHODS[kind] if args.profile=="development" else ("fedavg",)
                for method in legacy:
                    if reuse:
                        path=old/name/f"{kind}_{method}.json"
                        r=dict(read_json(path)["result"],origin="v02_reused")
                        if (r["seed"],r["scenario"],r["model"],r["method"])!=(seed,name,kind,method):
                            raise ValueError("Baseline identity differs")
                        inherited.append(r)
                    else:
                        r=checkpoint(cell/f"{kind}_{method}.json",(seed,name,kind,method),profile["rounds"],
                            lambda: legacy_federated(kind,method,x,y,rare,seed,profile,spec,ref,selected,device,classes))
                        inherited.append(dict(r,origin="v03_legacy_control"))
                for method in NEW_METHODS[kind]:
                    expected+=1
                    r=checkpoint(cell/f"{kind}_{method}.json",(seed,name,kind,method),profile["rounds"],
                        lambda: run_new(kind,method,x,y,rare,seed,profile,spec,ref,selected,
                                        device,classes,pop,benign,cfg))
                    rows.append(r)
    frame=pd.DataFrame(rows+inherited)
    keys=["seed","scenario","model","method"]
    if len(rows)!=expected or frame.duplicated(keys).any():
        raise ValueError("Incomplete or duplicated experiment matrix")
    if args.profile=="development" and (len(rows)!=552 or len(inherited)!=576):
        raise ValueError("Unexpected development matrix size")
    frame.to_csv(out/"metrics.csv",index=False,lineterminator="\n")
    # Pair within seed/scenario/model; preserve seed-level effects separately.
    new=pd.DataFrame(rows)
    cols=["macro_f1","mcc","rare_recall"]
    paired=new.merge(pd.DataFrame(inherited).query("method == 'fedavg'")[keys[:-1]+cols],
                     on=keys[:-1],suffixes=("","_fedavg"),validate="many_to_one")
    for c in cols:
        paired[f"delta_{c}"]=paired[c]-paired[f"{c}_fedavg"]
    scalar=[c for c in paired.columns if c not in {"confusion","class_support","per_class_recall"}]
    paired[scalar].to_csv(out/"paired_fedavg.csv",index=False,lineterminator="\n")
    frame.groupby(["model","method","origin"],sort=True).agg(
        runs=("macro_f1","size"), mean_macro_f1=("macro_f1","mean"),mean_mcc=("mcc","mean"),
        mean_rare_recall=("rare_recall","mean"),mean_seconds=("seconds","mean")
    ).reset_index().to_csv(out/"summary.csv",index=False,lineterminator="\n")
    paired.groupby(["seed","model","method"],sort=True)[[f"delta_{c}" for c in cols]].mean().reset_index().to_csv(
        out/"paired_seed_summary.csv",index=False,lineterminator="\n")
    diagnostics=["zero_step_rate","fallback_rate","mean_support_suppression","mean_fault_direct_norm",
                 "mean_max_weight","mean_effective_clients","mean_clip_fraction",
                 "max_representation_delta","population_macro_f1","population_mcc",
                 "population_rare_recall","population_fpr","population_tpr"]
    new.groupby(["model","method","scenario"],sort=True)[diagnostics].mean().reset_index().to_csv(
        out/"diagnostic_summary.csv",index=False,lineterminator="\n")
    write_json(out/"completion.json",dict(new_runs=len(rows),comparison_runs=len(inherited),
               comparison_origin="v02_reused" if reuse else "v03_legacy_control",publication_eligible=False))
    seal(out);verify(out)
    print(f"COMPLETE: {len(rows)} new runs, {len(inherited)} controls; {out}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset",choices=REGISTRY)
    src.add_argument("--synthetic",action="store_true")
    p.add_argument("--profile",choices=PROFILES,default="development")
    p.add_argument("--baseline",default=str(BASELINE))
    p.add_argument("--out",required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.synthetic!=(args.profile=="smoke"):
        p.error("Synthetic data are reserved for smoke")
    run(args)


if __name__=="__main__":
    main()

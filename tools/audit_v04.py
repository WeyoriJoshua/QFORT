"""Independent Q-FORT v0.4 archive audit. Requires numpy/pandas only.

Usage: python audit.py CIC.zip TON.zip --out audit_output
Reads archives without extracting or redistributing memberships/traffic.
Does not retrain models, authenticate the publisher's CSV, or reproduce logits.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

SEEDS=(101,103,107,109,113)
PRIMARY=("iid_clean","non_iid_clean","concentrated_clean","concentrated_missing",
         "stale_full","stale_missing","reverse_full","reverse_missing")
MODELS=("mlp","periodic","quantum","quantum_noent")
BASE=("fedavg","median","trimmed","reference","cosine_trust","qfort")
EXTRA=("reference_empty","representation_shift","noise_40_missing")
KEY=["seed","scenario","model","method"]
METRICS=["macro_f1","mcc","rare_recall","population_macro_f1","population_fpr",
         "population_tpr","population_ap","fpr01_test_fpr","fpr01_test_tpr",
         "fpr01_test_rare_recall","fpr01_test_macro_f1","fpr05_test_fpr","fpr05_test_tpr",
         "fpr05_test_rare_recall","fpr05_test_macro_f1","mean_support_suppression",
         "mean_fault_direct_norm","seconds"]
METHODS={m:BASE for m in MODELS}
METHODS["quantum"]=BASE+("qfort_no_specialist","qfort_uniform")
METHODS["quantum_noent"]=("fedavg","qfort")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fingerprint(x):
    return digest(np.asarray(x,dtype="<i8").tobytes())


def eq(a,b,msg,atol=1e-9):
    require(np.allclose(a,b,rtol=1e-10,atol=atol,equal_nan=True),msg)


def expected_keys():
    return {(seed,s,m,method) for seed in SEEDS for s in PRIMARY+EXTRA for m in MODELS
            for method in (METHODS[m] if s in PRIMARY else
                           ("fedavg","qfort") if s=="reference_empty" else
                           (() if m=="mlp" else ("fedavg","qfort","qfort_euclidean")) if s=="representation_shift" else
                           ("fedavg","qfort") if m=="quantum_noent" else ("fedavg","median","qfort"))}


def confusion_metrics(matrix,benign,rare):
    a=np.asarray(matrix,dtype=float)
    require(a.ndim==2 and a.shape[0]==a.shape[1] and np.isfinite(a).all() and (a>=0).all(),"confusion")
    s,p=a.sum(1),a.sum(0);n=s.sum();tp=np.diag(a)
    recall=np.divide(tp,s,out=np.zeros_like(s),where=s!=0)
    f1=np.divide(2*tp,s+p,out=np.zeros_like(s),where=s+p!=0)
    d=np.sqrt(max(0.,(n*n-p@p)*(n*n-s@s)))
    fp=a[benign,:].sum()-a[benign,benign];det=a.sum()-s[benign]-p[benign]+a[benign,benign]
    return dict(macro_f1=float(f1.mean()),mcc=float((n*tp.sum()-s@p)/d if d else 0),
                rare_recall=float(recall[rare].mean()),balanced_accuracy=float(recall.mean()),
                per_class_recall=recall,class_support=s,estimated_rows=n,
                fpr=fp/s[benign],tpr=det/(n-s[benign]),precision=det/(det+fp) if det+fp else 0,
                false_alerts=fp,alerts=det+fp)


def audit(path):
    with zipfile.ZipFile(path) as z:
        names={}
        roots=set()
        for i in z.infolist():
            if i.is_dir():continue
            parts=i.filename.replace("\\","/").split("/")
            require(len(parts)>1 and all(p not in ("",".","..") for p in parts),"invalid ZIP path")
            roots.add(parts[0]);rel="/".join(parts[1:])
            require(rel not in names,"duplicate ZIP path");names[rel]=i.filename
        require(len(roots)==1,"multiple archive roots")
        def read(n):return z.read(names[n])
        def js(n):return json.loads(read(n))
        def npz(n):
            with np.load(io.BytesIO(read(n)),allow_pickle=False) as o:
                return {k:o[k] for k in o.files}
        h=js("sha256.json")
        require(set(h)==set(names)-{"sha256.json"},"inventory mismatch")
        for n,d in h.items():require(digest(read(n))==d,"hash mismatch: "+n)
        m=js("manifest.json");c=js("completion.json");data=js("data_audit.json");hold=js("holdout_audit.json")
        require(m["version"]=="0.4.0" and m["expected_runs"]==1020 and c["runs"]==1020 and c["rounds"]==25500,
                "manifest/completion")
        require(m["configuration"]["seeds"]==list(SEEDS) and not c["publication_eligible"],"profile")
        require(m["source"]["observed_sha256"]==data["source_sha256"],"source fingerprint")
        require(m["source"]["rows_observed"]==m["source"]["rows"]==data["raw_rows"],"source row count")
        classes=data["classes"];benign=classes.index("benign");nclasses=len(classes)
        for cl in classes:require(data["raw_class_counts"][cl]==data["consistent_class_counts"][cl]+data["conflicting_class_counts"][cl],"class counts")
        require(data["raw_rows"]==data["consistent_rows"]+data["conflicting_rows"],"row total")
        parity=js("quantum_parity.json");parity_max=max(r[k] for r in parity for k in ("gradient_error","value_error","periodic_error"))
        require(parity_max<1e-8,"parity")
        hmem=npz("holdout_memberships.npz");split=["train","validation","reference","calibration","test"]
        all_ids=np.concatenate([hmem[k] for k in split]);n=data["unique_consistent_groups"]
        require(len(all_ids)==n and np.array_equal(np.sort(all_ids),np.arange(n)),"outer split overlap/omission")
        for k in split:
            require(fingerprint(hmem[k])==hold["splits"][k]["sha256"] and len(hmem[k])==hold["splits"][k]["groups"],"split hash")
        eq(np.sum([hold["splits"][k]["class_groups"] for k in split],0),[data["unique_groups_by_class"][cl] for cl in classes],"group class accounting")
        eq(np.sum([hold["splits"][k]["class_rows"] for k in split],0),[data["consistent_class_counts"][cl] for cl in classes],"row class accounting")
        for split_name,sample_name,weights_key,audit_key in (
             ("calibration","calibration_selected","calibration_weights","calibration"),
             ("test","test_selected","test_weights","population_test")):
            ids=hmem[sample_name];w=hmem[weights_key];a=hold[audit_key]
            require(np.isin(ids,hmem[split_name]).all() and len(np.unique(ids))==len(ids),"sample membership")
            require(fingerprint(ids)==a["selected_sha256"] and np.isfinite(w).all() and (w>0).all(),"sample fingerprint/weights")
            starts=0
            for row in a["audit"]:
                end=starts+row["selected_groups"];eq(w[starts:end].sum(),row["estimated_rows"],"weight class total",1e-5);starts=end
            require(starts==len(w),"sample length")
        require(np.isin(hmem["capped_test"],hmem["test"]).all() and fingerprint(hmem["capped_test"])==hold["capped_test_sha256"],"capped test")
        test_support=np.array([a["estimated_rows"] for a in hold["population_test"]["audit"]])
        cal_support=np.array([a["estimated_rows"] for a in hold["calibration"]["audit"]])
        frames=pd.read_csv(io.BytesIO(read("metrics.csv")))
        require(set(map(tuple,frames[KEY].to_numpy()))==expected_keys() and len(frames)==1020,"matrix")
        indexed=frames.set_index(KEY);rounds=0;bounded=0;zero=0;fallback=0;cal_violation=0;selected_round_checks=0
        rep_fallback_changes=0;radius_change=0.;max_rep=0.;max_bound_excess=0.;partition_count=0
        fallback_scenarios={}; reference_support_coverage=[]
        # Validate membership, matching within each scenario and client grouping.
        for seed in SEEDS:
            folder=f"seed_{seed}";a=js(folder+"/audit.json");g=npz(folder+"/groups.npz")
            for k in ("train","validation"):
                require(np.isin(g[k],hmem[k]).all() and fingerprint(g[k])==a["selected_"+k],"seed subgroup")
            eq(sum(a["train_sample_rows"]),len(g["train"]),"training size")
            target=a["concentrated_target"];rare=a["rare_targets"];refsets={};clientsets={}
            for s in PRIMARY+EXTRA:
                d=js(f"{folder}/{s}/design.json");part=npz(f"{folder}/{s}/partition.npz");ref=part["reference"]
                require(np.isin(ref,hmem["reference"]).all() and len(np.unique(ref))==len(ref)==d["reference_groups"],"reference group isolation")
                eq(sum(d["reference_support"]),len(ref),"reference count")
                allocations=[part[f"client_{j}"] for j in range(10)]
                require(np.array_equal(np.sort(np.concatenate(allocations)),np.arange(len(g["train"]))),"train allocations")
                distinct=[np.unique(g["train"][ids]) for ids in allocations]
                require(len(np.unique(np.concatenate(distinct)))==sum(map(len,distinct)),"feature group across clients")
                eq([len(x) for x in allocations],np.array(d["client_counts"]).sum(1),"client counts")
                eq(np.array(d["client_counts"]).sum(0),a["train_sample_rows"],"client class totals")
                if s not in ("iid_clean","non_iid_clean"):
                    require(np.sum(np.array(d["client_counts"])[:,target]>0)==2,"concentration")
                if "missing" in s:require(d["reference_support"][target]==0,"missing target")
                if s=="reference_empty":require(len(ref)==0,"empty reference")
                refsets[s]=ref;clientsets[s]=allocations;partition_count+=1
            for full,missing in (("concentrated_clean","concentrated_missing"),("stale_full","stale_missing"),("reverse_full","reverse_missing")):
                require(len(refsets[full])==len(refsets[missing]),"reference budget")
                require(all(np.array_equal(x,y) for x,y in zip(clientsets[full],clientsets[missing])),"matched clients")
            for model in MODELS:
                t=js(f"{folder}/tuning_{model}.json")
                require(t["selected"]["validation"]["macro_f1"]==max(x["validation"]["macro_f1"] for x in t["trials"]),"tuning selection")
            for key in sorted(k for k in expected_keys() if k[0]==seed):
                _,s,model,method=key;o=js(f"{folder}/{s}/{model}_{method}.json");r=o["result"]
                require(tuple(r[k] for k in KEY)==key,"result key")
                for field in frames.columns.difference(KEY):
                    x,y=r[field],indexed.loc[key,field]
                    if x is None:require(pd.isna(y),"null mismatch")
                    elif isinstance(x,str):require(x==y,"result string")
                    else:eq(float(x),float(y),"CSV mismatch "+field)
                tr=o["trajectory"];require(len(tr)==25 and [v["round"] for v in tr]==list(range(1,26)),"trajectory")
                selected=int(np.argmax([v["validation_macro_f1"] for v in tr]))+1
                require(selected==r["selected_round"],"checkpoint selected by validation")
                eq(r["validation_macro_f1"],tr[selected-1]["validation_macro_f1"],"checkpoint validation")
                selected_round_checks+=1
                for field in ("fallback_rate","zero_step_rate"):
                    eq(r[field],np.mean([v[field.replace("_rate","")] for v in tr]),"round summary")
                for part,prefix in (("capped_test",""),("population_argmax","population_")):
                    info=o[part];recal=confusion_metrics(info["confusion"],benign,rare)
                    for k in ("macro_f1","mcc","rare_recall","balanced_accuracy","class_support","per_class_recall"):
                        eq(info[k],recal[k],"confusion "+k,1e-5)
                    for k in ("macro_f1","mcc","rare_recall"):eq(r[prefix+k],recal[k],"result confusion")
                    if prefix:
                        eq(recal["class_support"],test_support,"test sample weighted support",1e-4)
                        for k in ("fpr","tpr","precision"):eq(r[prefix+k],recal[k],"population "+k)
                for k,tag,threshold in ((0,"fpr01",.01),(1,"fpr05",.05)):
                    item=o["calibrated_test"][k];cal=item["calibration"];v=item["test"]
                    require(cal["target_fpr"]==threshold and cal["calibration_fpr"]<=threshold+1e-12,"calibration target")
                    eq(cal["benign_weight"],cal_support[benign],"calibration benign weight",1e-4)
                    eq(r[tag+"_calibration_fpr"],cal["calibration_fpr"],"calibration record")
                    recal=confusion_metrics(v["confusion"],benign,rare)
                    eq(recal["class_support"],test_support,"calibrated test weighted support",1e-4)
                    for f in ("fpr","tpr","precision","rare_recall","macro_f1","false_alerts"):
                        eq(v[f],recal[f],"calibrated confusion",1e-5)
                        eq(r[tag+"_test_"+f],recal[f],"calibrated result",1e-5)
                require(o["calibrated_test"][0]["calibration"]["threshold"]>=o["calibrated_test"][1]["calibration"]["threshold"],"threshold ordering")
                require(r["fpr01_test_tpr"]<=r["fpr05_test_tpr"]+1e-10 and r["fpr01_test_fpr"]<=r["fpr05_test_fpr"]+1e-10,"alert ordering")
                for v in tr:
                    rounds+=1;zero+=bool(v["zero_step"]);fallback+=bool(v["fallback"])
                    if v["fallback"]:fallback_scenarios[s]=fallback_scenarios.get(s,0)+1
                    norms=np.asarray(v["raw_norms"]);sc=np.asarray(v["clip_scales"])
                    require(len(norms)==10 and np.isfinite(norms).all() and (norms>=0).all(),"norms")
                    eq(v["radius"],np.clip(2*np.median(norms),.05,2),"all norm median")
                    if method.startswith("qfort"):
                        bounded+=1;w=np.asarray(v["weights"]);terms=np.asarray(v["contribution_norms"])
                        eq(w.sum(),1,"weight normalization")
                        require(w.min()>=0.025-1e-10 and w.max()<=.2+1e-10,"weight bounds")
                        eq(sc,np.minimum(1.,v["radius"]/np.maximum(norms,1e-30)),"clip rule")
                        eq(terms,w*sc*norms,"direct contribution norms")
                        eq(v["max_direct_bound"],.2*v["radius"],"bound radius")
                        max_bound_excess=max(max_bound_excess,float(terms.max()-v["max_direct_bound"]),v["step_norm"]-v["radius"])
                        require(terms.max()<=v["max_direct_bound"]+1e-10 and v["step_norm"]<=v["radius"]+1e-10,"direct bound")
                        if v["fallback"]:eq(w,np.full(10,.1),"fallback weights")
                        if s=="reference_empty":require(v["fallback"] and v["reference_coverage"]==0,"empty reference fallback")
                        if v.get("representation") and method!="qfort_euclidean":
                            rr=v["representation"];max_rep=max(max_rep,rr["max_logit_delta"]);radius_change=max(radius_change,rr["radius_delta"])
                            rep_fallback_changes+=bool(rr["fallback_changed"])
                for k in ("max_representation_delta","max_radius_delta"):
                    vals=[v["representation"]["max_logit_delta" if k=="max_representation_delta" else "radius_delta"] for v in tr if v.get("representation") is not None]
                    if vals:eq(r[k],max(vals),"representation summary")
        require(rounds==25500,"round count")
        # Cross-check CSV means and baseline-pair summaries.
        summary=pd.read_csv(io.BytesIO(read("summary.csv"))).set_index(["scenario","model","method"])
        calc=frames.groupby(["scenario","model","method"])[summary.columns.tolist()].mean()
        eq(calc.sort_index().to_numpy(),summary.sort_index().to_numpy(),"summary CSV")
        pair=pd.read_csv(io.BytesIO(read("paired_fedavg.csv"))).set_index(KEY).sort_index()
        for field in [k.removeprefix("delta_") for k in pair if k.startswith("delta_")]:
            eq(pair[field]-pair[field+"_fedavg"],pair["delta_"+field],"paired difference")
            base=frames[frames.method=="fedavg"].set_index(KEY[:3])[field]
            eq(pair[field+"_fedavg"],[base.loc[k[:3]] for k in pair.index],"paired baseline")
        report=dict(dataset=m["source"]["dataset"],archive=path.name,archive_sha256=digest(path.read_bytes()),
            archive_files=len(names),verified_hashes=len(h),commit=m["commit"],rows=data["raw_rows"],
            conflicting_rows=data["conflicting_rows"],consistent_rows=data["consistent_rows"],groups=n,
            classes=classes,source_sha256=m["source"]["observed_sha256"],source_hash_status=m["source"]["hash_status"],
            seeds=list(SEEDS),runs=len(frames),rounds=rounds,partition_checks=partition_count,
            checkpoint_selection_checks=selected_round_checks,bounded_rounds=bounded,zero_steps=zero,fallback_rounds=fallback,
            fallback_by_scenario=fallback_scenarios,max_bound_excess=max_bound_excess,
            representation_max_logit= max_rep,representation_max_radius_change=radius_change,
            representation_fallback_changes=rep_fallback_changes,parity_max_error=parity_max,
            split_class_rows={k:hold["splits"][k]["class_rows"] for k in split},
            split_class_groups={k:hold["splits"][k]["class_groups"] for k in split},
            rare_classes=[classes[i] for i in rare],population_test_support=test_support.tolist(),
            calibration_support=cal_support.tolist(),calibration_cap_violations=cal_violation,
            elapsed_seconds=float(frames.seconds.sum()),status="PASS archive consistency, not independently reproduced training")
        return report,frames


def analyses(frame):
    core=frame[frame.scenario.isin(PRIMARY)].copy()
    means=core.groupby(["dataset","model","method"])[METRICS].mean().reset_index()
    all_means=frame.groupby(["dataset","scenario","model","method"])[METRICS].mean().reset_index()
    comparisons=[]
    for dataset,d in core.groupby("dataset"):
        for model in MODELS:
            x=d[(d.model==model)&(d.method=="qfort")].set_index(["seed","scenario"])
            for comparator in METHODS[model]:
                if comparator=="qfort":continue
                y=d[(d.model==model)&(d.method==comparator)].set_index(["seed","scenario"])
                for metric in METRICS:
                    delta=x[metric]-y[metric]
                    if delta.isna().all():continue
                    seed_delta=delta.groupby("seed").mean()
                    comparisons.append(dict(dataset=dataset,model=model,comparator=comparator,metric=metric,
                        comparison="aggregation",mean_delta=seed_delta.mean(),seed_sd=seed_delta.std(ddof=1),
                        positive_seeds=int((seed_delta>0).sum()),negative_seeds=int((seed_delta<0).sum()),
                        positive_cells=int((delta>0).sum()),negative_cells=int((delta<0).sum()),seed_deltas=";".join(map(str,seed_delta))))
        x=d[(d.model=="quantum")&(d.method=="qfort")].set_index(["seed","scenario"])
        for model in ("mlp","periodic","quantum_noent"):
            y=d[(d.model==model)&(d.method=="qfort")].set_index(["seed","scenario"])
            for metric in METRICS:
                delta=x[metric]-y[metric];seed_delta=delta.groupby("seed").mean()
                comparisons.append(dict(dataset=dataset,model="quantum",comparator=model,metric=metric,
                    comparison="architecture",mean_delta=seed_delta.mean(),seed_sd=seed_delta.std(ddof=1),
                    positive_seeds=int((seed_delta>0).sum()),negative_seeds=int((seed_delta<0).sum()),
                    positive_cells=int((delta>0).sum()),negative_cells=int((delta<0).sum()),seed_deltas=";".join(map(str,seed_delta))))
    calibration=[]
    for (ds,model,method),d in frame.groupby(["dataset","model","method"]):
        for tag,target in (("fpr01",.01),("fpr05",.05)):
            calibration.append(dict(dataset=ds,model=model,method=method,target=target,n=len(d),
               mean_calibration_fpr=d[tag+"_calibration_fpr"].mean(),mean_test_fpr=d[tag+"_test_fpr"].mean(),
               mean_test_tpr=d[tag+"_test_tpr"].mean(),exceed_test=int((d[tag+"_test_fpr"]>target+1e-12).sum()),
               zero_rare_recall=int((d[tag+"_test_rare_recall"]==0).sum())))
    return means,all_means,pd.DataFrame(comparisons),pd.DataFrame(calibration)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archives",nargs=2,type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);reports=[];tables=[]
    for path in a.archives:
        r,f=audit(path);reports.append(r);f.insert(0,"dataset",r["dataset"]);tables.append(f);print(r["dataset"],r["status"],flush=True)
    require({r["dataset"] for r in reports}=={"nf_ton_v2","nf_cic_v2"},"expected two distinct datasets")
    (a.out/"integrity.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")
    for name,table in zip(("core_means","scenario_means","paired_seed_comparisons","calibration"),analyses(pd.concat(tables))):
        table.to_csv(a.out/(name+".csv"),index=False,lineterminator="\n")
    print("COMPLETE")


if __name__=="__main__":
    main()

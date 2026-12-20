"""Audit v0.6 and v0.5 archives and reproduce aggregate reliability-boundary evidence.

Inputs are local full ZIP archives; publish only the generated aggregates.
No raw-source authentication or independent retraining is implied.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from qfort.v05.audit import audit_run as audit_v05
from qfort.v06.audit import audit_run as audit_v06, summarize as operating_summary
from tools.audit_v05_external import extract_archive

KEYS = ["seed", "scenario", "model", "method"]
FIELDS = [
    "population_macro_f1", "population_mcc", "population_rare_recall",
    "population_fpr", "population_tpr", "population_partial_auc",
    "population_ap", "group_macro_f1", "ambiguous_accuracy", "consistent_accuracy",
    "fpr01_calibration_fpr", "fpr01_test_fpr", "fpr01_test_tpr",
    "fpr01_test_rare_recall", "fpr05_test_fpr", "fpr05_test_tpr",
    "fpr05_test_rare_recall", "mean_support_suppression", "mean_fault_weight",
    "mean_fault_direct_norm", "mean_blend", "mean_reference_coverage",
    "fallback_rate", "zero_step_rate", "seconds", "parameters",
    "communication_payload_bytes",
]
PAIR_FIELDS = [
    "population_macro_f1", "population_rare_recall", "fpr01_test_fpr",
    "fpr01_test_tpr", "fpr01_test_rare_recall",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def comparisons(frame):
    """Within-corpus matched differences; no pseudo-replicate significance tests."""
    rows = []
    for dataset, d in frame.groupby("dataset"):
        scopes = [("all","all",d)]
        scopes.extend(("scenario",name,g) for name,g in d.groupby("scenario"))
        scopes.extend(("model",name,g) for name,g in d.groupby("model"))
        for scope, name, g in scopes:
            wide = g.pivot(index=["seed","scenario","model"],columns="method",values=PAIR_FIELDS)
            for focal in ["qfort","qfort_adaptive"]:
                for other in sorted(set(g.method)-{focal}):
                    for metric in PAIR_FIELDS:
                        delta = wide[metric][focal]-wide[metric][other]
                        seed = delta.groupby("seed").mean()
                        rows.append(dict(dataset=dataset,scope=scope,cell=name,focal=focal,
                            control=other,endpoint=metric,pairs=len(delta),
                            mean_delta=delta.mean(),positive_pairs=int((delta>1e-10).sum()),
                            negative_pairs=int((delta < -1e-10).sum()),
                            positive_seed_means=int((seed>1e-10).sum()),
                            negative_seed_means=int((seed < -1e-10).sum()),
                            seed_mean_min=seed.min(),seed_mean_max=seed.max()))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--development",type=Path,nargs=2,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    frames=[];checks={};roles=[];recalls=[];operating=None
    with tempfile.TemporaryDirectory(prefix="qfort_v06_audit_") as temp:
        for i,path in enumerate([a.archive,*a.development]):
            root=extract_archive(path,Path(temp)/str(i))
            manifest=read_json(root/"manifest.json")
            dataset=manifest["source"]["dataset"]
            if dataset in checks or (i==0 and dataset!="nf_bot_v2") or (i>0 and dataset not in {"nf_cic_v2","nf_ton_v2"}):
                raise ValueError("Unexpected or duplicate dataset")
            audit=(audit_v06 if i==0 else audit_v05)(root)
            data=read_json(root/"data_audit.json")
            hold=read_json(root/"holdout_audit.json")
            with path.open("rb") as f:
                archive_hash=hashlib.file_digest(f,"sha256").hexdigest()
            checks[dataset]=dict(archive=path.name,archive_sha256=archive_hash,
                source=manifest["source"],training_commit=manifest["commit"],audit=audit,
                data=data, calibration_sample=hold["calibration"]["audit"],
                test_sample=hold["population_test"]["audit"])
            for role, v in hold["splits"].items():
                n=sum(v["class_rows"].values())
                roles.append(dict(dataset=dataset,role=role,rows=n,benign=v["class_rows"]["benign"],
                    benign_fraction=v["class_rows"]["benign"]/n))
            d=pd.read_csv(root/"metrics.csv").assign(dataset=dataset,prespecified_gate=i==0)
            frames.append(d)
            if i==0:
                operating_summary(root,Path(temp)/"operating")
                operating=pd.read_csv(Path(temp)/"operating"/"operating_points.csv")
                classes=sorted(data["class_rows"])
                for record in d[KEYS].itertuples(index=False,name=None):
                    seed,scenario,model,method=record
                    obj=read_json(root/f"seed_{seed}"/scenario/f"{model}_{method}.json")
                    views=[("argmax",obj["population_argmax"]["flow"])]
                    views.extend((f"fpr{int(v['calibration']['target_fpr']*100):02d}", v["test"]["flow"])
                                 for v in obj["calibrated_test"])
                    for view,v in views:
                        for c,r in zip(classes,v["per_class_recall"]):
                            recalls.append(dict(zip(KEYS,record),view=view,label=c,recall=r))
                # Exact census benign-pair granularity and highest-score tie diagnostic.
                mass_rows=[];tie_rows=[]
                with np.load(root/"holdout_memberships.npz",allow_pickle=False) as membership:
                    benign=classes.index("benign")
                    for split in ["calibration","test"]:
                        mask=membership[split+"_selected"][:,1]==benign
                        bw=membership[split+"_weights"][mask]
                        share=bw/bw.sum()
                        mass_rows.append(dict(split=split,benign_pairs=len(bw),benign_rows=int(bw.sum()),
                            max_pair_share=float(share.max()),top5_share=float(np.sort(share)[-5:].sum()),
                            pairs_over_1pct=int((share>.01).sum()),
                            mass_of_pairs_over_1pct=float(share[share>.01].sum())))
                    mask=membership["calibration_selected"][:,1]==benign
                    bw=membership["calibration_weights"][mask]
                    for record in d[KEYS+["fpr01_calibration_fpr"]].itertuples(index=False,name=None):
                        seed,scenario,model,method,fpr=record
                        with np.load(root/f"seed_{seed}"/scenario/f"{model}_{method}_predictions.npz",allow_pickle=False) as arrays:
                            score=arrays["calibration_score"][mask]
                            top_share=float(bw[score==score.max()].sum()/bw.sum())
                        forced=top_share>.01+1e-12
                        if forced and fpr>1e-12:
                            raise ValueError("Highest benign tie exceeds target yet was alerted")
                        tie_rows.append(dict(method=method,top_tie_exceeds=forced,
                            zero_calibration=fpr<=1e-12,calibration_at_most_0_1pct=fpr<=.001+1e-12))
                csv(pd.DataFrame(mass_rows),out/"bot_benign_mass.csv")
                csv(pd.DataFrame(tie_rows).groupby("method").agg(
                    runs=("method","size"),top_tie_exceeds=("top_tie_exceeds","sum"),
                    zero_calibration=("zero_calibration","sum"),
                    calibration_at_most_0_1pct=("calibration_at_most_0_1pct","sum")).reset_index(),
                    out/"bot_calibration_granularity.csv")
    f=pd.concat(frames,ignore_index=True)
    group=["dataset","method"]
    csv(f.groupby(group)[FIELDS].mean().reset_index(),out/"method_means.csv")
    csv(f.groupby(group+["scenario","model"])[FIELDS].mean().reset_index(),out/"cell_means.csv")
    csv(f.groupby(group+["model"])[FIELDS].mean().reset_index(),out/"model_means.csv")
    csv(f.groupby(group+["scenario"])[FIELDS].mean().reset_index(),out/"scenario_means.csv")
    csv(comparisons(f),out/"paired_contrasts.csv")
    csv(pd.DataFrame(roles),out/"partition_prevalence.csv")
    gate=f.assign(compliant=f.fpr01_test_fpr<=.01+1e-12,
        compliant05=f.fpr05_test_fpr<=.05+1e-12,tpr80=f.fpr01_test_tpr>=.8,
        rare50=f.fpr01_test_rare_recall>=.5)
    gate["joint"]=gate.compliant & gate.tpr80 & gate.rare50
    gate["tpr80_compliant"]=gate.compliant & gate.tpr80
    csv(gate.groupby(group+["prespecified_gate"]).agg(runs=("seed","size"),
        compliant_01=("compliant","sum"),compliant_05=("compliant05","sum"),
        tpr80=("tpr80","sum"),rare50=("rare50","sum"),
        tpr80_compliant=("tpr80_compliant","sum"),joint_pass=("joint","sum"),
        max_rare01=("fpr01_test_rare_recall","max"),max_fpr01=("fpr01_test_fpr","max"),
        max_fpr05=("fpr05_test_fpr","max")).reset_index(),out/"operating_gate.csv")
    csv(pd.DataFrame(recalls).groupby(["method","view","label"]).recall.mean().reset_index(),
        out/"bot_class_recall.csv")
    csv(operating.groupby(["view","target_fpr","method"])[["actual_fpr","tpr","rare_recall",
        "target_recall","macro_f1","precision","precision_at_prior_01",
        "precision_at_prior_10","precision_at_prior_50"]].mean().reset_index(),out/"bot_operating_views.csv")
    primary=operating[(operating.view=="flow")&(operating.target_fpr==.01)]
    pair=primary.pivot(index=["seed","scenario","model"],columns="method",
                        values=["actual_fpr","tpr","rare_recall"])
    favorable=[]
    for method in ["qfort","qfort_adaptive"]:
        for control in sorted(set(primary.method)-{method}):
            yes=((pair["actual_fpr"][method]<=.01+1e-12)&
                 (pair["actual_fpr"][method]<=pair["actual_fpr"][control])&
                 (pair["tpr"][method]>pair["tpr"][control])&
                 (pair["rare_recall"][method]>=pair["rare_recall"][control]))
            favorable.append(dict(focal=method,control=control,cells=len(yes),favorable=int(yes.sum())))
    csv(pd.DataFrame(favorable),out/"bot_favorable_tradeoffs.csv")
    (out/"integrity.json").write_text(json.dumps(checks,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(f"PASS: audited {len(f)} runs across {len(checks)} sources; no retraining implied")


if __name__=="__main__":
    main()

"""Private evidence audit and aggregate export."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score
from qfort.v08.campaign import operational
from qfort.v08.statistics import paired_summary
from qfort.v02.io import read_json,write_json,digest,seal,verify
from .learnability import METHODS

def metrics(cal,test,yc,yt,k,benign,target):
    for z,y in ((cal,yc),(test,yt)):
        if z.shape!=(len(y),k) or not np.isfinite(z).all() or not np.isin(y,np.arange(k)).all():
            raise ValueError("Invalid score evidence")
    out=operational(cal,test,yc,yt,k,benign,target)
    for m in [out["raw"]]+[p["test"] for p in out["operating_points"]]:
        c=np.asarray(m["confusion"]);tp=np.diag(c);p=c.sum(0);s=c.sum(1)
        m["per_class_precision"]=np.divide(tp,p,out=np.zeros(k),where=p>0).tolist()
        m["per_class_f1"]=np.divide(2*tp,p+s,out=np.zeros(k),where=p+s>0).tolist()
        m["gate"]=bool(m["fpr"]<=.01 and m["tpr"]>=.8 and m["rare_recall"]>=.5)
    out["target_average_precision"]=float(average_precision_score(yt==target,softmax(test,axis=1)[:,target]))
    return out

def audit(root):
    root=Path(root);verify(root)
    m=read_json(root/"manifest.json");s=read_json(root/"summary.json")
    if m["schema"]!=2 or m["methods"]!=list(METHODS): raise ValueError("Schema mismatch")
    from qfort.v08.real_qualification import SEEDS
    if m["mode"] not in ("pilot","full") or m["seeds"]!=list(SEEDS if m["mode"]=="full" else (101,)) or m["epochs"]!=(25 if m["mode"]=="full" else 2): raise ValueError("Design mismatch")
    keys=[(seed,method) for seed in m["seeds"] for method in METHODS]
    rows=s["rows"]
    if [(r["seed"],r["method"]) for r in rows]!=keys or read_json(root/"progress.json")!=rows: raise ValueError("Summary mismatch")
    expected=set()
    for r in rows:
        path=root/"cells"/f'{r["seed"]}_{r["method"]}.json'
        pred=path.with_suffix(".npz");check=path.with_suffix(".sha256.json")
        expected.update(p.name for p in (path,pred,check))
        if read_json(check)!={"row":digest(path),"predictions":digest(pred)} or read_json(path)!=r: raise ValueError("Cell mismatch")
        v=r["validation"]
        if [c["parameter"] for c in v]!=([15,31] if r["method"]=="hgb" else [.03,.1]) or any(c["utility"]!=(c["macro_f1"]+c["target_recall"])/2 for c in v) or r["selected"]!=max(v,key=lambda c:c["utility"])["parameter"]: raise ValueError("Selection mismatch")
        with np.load(pred,allow_pickle=False) as a:
            actual=metrics(a["cal"],a["test"],a["yc"],a["yt"],len(m["classes"]),m["classes"].index("benign"),m["target"])
        if actual!=r["metrics"]: raise ValueError("Metric mismatch")
    if {p.name for p in (root/"cells").iterdir()}!=expected: raise ValueError("Unexpected cell inventory")
    contrasts=[]
    if len(m["seeds"])>1:
        index={(r["seed"],r["method"]):r["metrics"] for r in rows}
        for method in METHODS[1:]:
            for field in ("macro_f1","rare_recall","fpr","tpr"):
                a=[index[seed,method]["operating_points"][0]["test"][field] for seed in m["seeds"]]
                b=[index[seed,"ce"]["operating_points"][0]["test"][field] for seed in m["seeds"]]
                contrasts.append({"method":method,"metric":field,"contrast":paired_summary(a,b)})
    return {"mode":m["mode"],"cells":len(rows),"prediction_recomputed":True,"structural_audit":True,"gate_passes":sum(r["metrics"]["operating_points"][0]["test"]["gate"] for r in rows),"contrasts":contrasts,"publication_eligible":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--out");p.add_argument("--require-pilot",action="store_true");a=p.parse_args()
    root=Path(a.run);report=audit(root)
    if a.require_pilot and report["mode"]!="pilot": raise ValueError("Pilot required")
    if a.out:
        if report["mode"]!="full": raise ValueError("Full evidence required")
        out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
        for name in ("manifest.json","summary.json"): write_json(out/name,read_json(root/name))
        write_json(out/"audit.json",report);seal(out);verify(out)
    print(report,flush=True)

if __name__=="__main__": main()

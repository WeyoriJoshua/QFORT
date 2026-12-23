import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score,recall_score
from qfort.v05.data import outer_split
from qfort.v08.campaign import prepare
from qfort.v08.design import specialist_partition
from qfort.v08.real_qualification import SEEDS,SHARES
from qfort.v08.provenance import identity
from qfort.v08.predictions import save_predictions
from qfort.v02.io import write_json,read_json,digest,seal,verify
from qfort.v02.runner import predict
from qfort.v09.evidence import metrics
from .training import METHODS,train

def keys(seeds):
    return [[s,share,m,central] for s in seeds for share in SHARES for m in METHODS for central in (False,True)]

def audit(root):
    root=Path(root);verify(root)
    m=read_json(root/"manifest.json");rows=read_json(root/"summary.json")["rows"]
    if m["mode"] not in ("pilot","full"): raise ValueError("Mode")
    seeds=SEEDS if m["mode"]=="full" else (101,)
    rounds=25 if m["mode"]=="full" else 2
    if m["keys"]!=keys(seeds) or m["rounds"]!=rounds or [r["key"] for r in rows]!=m["keys"]: raise ValueError("Design mismatch")
    k=len(m["classes"]);b=m["classes"].index("benign")
    for i,r in enumerate(rows):
        p=root/"cells"/f"{i:05d}.json";z=p.with_suffix(".npz")
        if read_json(p)!=r or read_json(p.with_suffix(".sha256.json"))!={"row":digest(p),"pred":digest(z)}: raise ValueError("Cell mismatch")
        if r["selected"]!=max(r["validation"],key=lambda v:v["utility"])["lr"]: raise ValueError("Selection mismatch")
        with np.load(z,allow_pickle=False) as a:
            if metrics(a["cal"],a["test"],a["yc"],a["yt"],k,b,m["target"])!=r["metrics"]: raise ValueError("Metric mismatch")
        if len(r["trace"])!=rounds or any(sum(t["exposure"])!=sum(r["client_sizes"]) for t in r["trace"]): raise ValueError("Exposure mismatch")
    for a,b in zip(rows[::2],rows[1::2]):
        if a["target_counts"]!=b["target_counts"] or a["client_sizes"]!=b["client_sizes"]: raise ValueError("Partition mismatch")
        if a["trace"]!=b["trace"]: raise ValueError("Matched exposure/step mismatch")
    return {"mode":m["mode"],"cells":len(rows),"prediction_recomputed":True,"matched_exposure":True,"publication_eligible":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["nf_bot_v2","ciciot2023"],required=True)
    p.add_argument("--csv-dir");p.add_argument("--cache");p.add_argument("--out",required=True)
    p.add_argument("--mode",choices=["pilot","full"],default="pilot")
    a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if a.dataset=="nf_bot_v2":
        from qfort.v05.data import load_store
        from qfort.v06.protocol import validate_store,HOLDOUT_SEED
        store,source=load_store(a.dataset)
        validate_store(store,source)
    else:
        if not a.csv_dir or not a.cache:
            p.error("CICIoT2023 requires --csv-dir and --cache")
        from qfort.v07.data import source_files,fingerprint_source,load_store,validate_headers,identify_layout
        from qfort.v07.protocol import HOLDOUT_SEED
        paths=source_files(a.csv_dir)
        validate_headers(paths,identify_layout(paths))
        source=fingerprint_source(paths)
        store=load_store(paths,source,"rich",a.cache)
    splits=outer_split(store,seed=HOLDOUT_SEED)
    import numpy as np
    h=store.hist[splits["train"]]
    counts=np.count_nonzero(h[np.count_nonzero(h,axis=1)==1],axis=0)
    target=min((c for c in range(len(store.classes)) if store.classes[c]!="benign"),key=lambda c:(counts[c],c))


    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    seeds=SEEDS if a.mode=="full" else (101,)
    rounds=25 if a.mode=="full" else 2
    k=len(store.classes);benign=list(store.classes).index("benign")
    manifest={"identity":identity(source,a.dataset),"mode":a.mode,"rounds":rounds,"classes":list(store.classes),"target":int(target),"keys":keys(seeds)}
    mp=root/"manifest.json"
    if mp.exists():
        if read_json(mp)!=manifest: raise ValueError("Resume manifest mismatch")
    elif any(root.iterdir()): raise ValueError("Nonempty output")
    else: write_json(mp,manifest)
    if (root/"sha256.json").exists(): print(audit(root));return
    for f in root.glob("cells/*.part"): f.unlink()
    for n in ("summary.json.part","sha256.json.part"): (root/n).unlink(missing_ok=True)
    rows=[];last=None
    for i,key in enumerate(manifest["keys"]):
        seed,share,method,central=key
        if seed!=last:
            data,_=prepare(store,splits,seed,target);last=seed
        x,y=data["train"];xv,yv=data["validation"];xc,yc=data["calibration"];xt,yt=data["test"]
        pools,counts=specialist_partition(y.numpy(),target,share,seed)
        path=root/"cells"/f"{i:05d}.json";z=path.with_suffix(".npz");check=path.with_suffix(".sha256.json")
        if check.exists():
            if read_json(check)!={"row":digest(path),"pred":digest(z)}: raise ValueError("Checkpoint mismatch")
            row=read_json(path)
            if row["key"]!=key: raise ValueError("Key mismatch")
        else:
            candidates=[];best=None
            for lr in (.03,.1):
                model,trace=train(x,y,pools,k,method,seed,lr,rounds,central)
                pred=predict(model,xv).numpy().argmax(1)
                f=float(f1_score(yv.numpy(),pred,labels=list(range(k)),average="macro",zero_division=0))
                r=float(recall_score(yv.numpy(),pred,labels=[target],average="macro",zero_division=0))
                u=(f+r)/2
                candidates.append({"lr":lr,"macro_f1":f,"target_recall":r,"utility":u})
                if best is None or u>best[0]: best=(u,lr,model,trace)
            cal=predict(best[2],xc).numpy();test=predict(best[2],xt).numpy()
            row={"key":key,"selected":best[1],"validation":candidates,"trace":best[3],"target_counts":counts.tolist(),"client_sizes":[len(p) for p in pools],"metrics":metrics(cal,test,yc.numpy(),yt.numpy(),k,benign,target)}
            save_predictions(z,cal,test,yc.numpy(),yt.numpy());write_json(path,row);write_json(check,{"row":digest(path),"pred":digest(z)})
        rows.append(row);print(f"Completed {i+1}/{len(manifest['keys'])}",key,flush=True)
    write_json(root/"summary.json",{"rows":rows,"publication_eligible":False});seal(root);print(audit(root),flush=True)

if __name__=="__main__": main()

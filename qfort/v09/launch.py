import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score,recall_score
from qfort.v05.data import outer_split
from qfort.v08.campaign import prepare,operational
from qfort.v08.real_qualification import SEEDS
from qfort.v08.provenance import identity
from qfort.v02.io import write_json,read_json,digest,seal,verify
from qfort.v08.predictions import save_predictions
from .evidence import metrics,audit
from .learnability import METHODS,fit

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

    root=Path(a.out)
    root.mkdir(parents=True,exist_ok=True)
    seeds=SEEDS if a.mode=="full" else (101,)
    epochs=25 if a.mode=="full" else 2
    k=len(store.classes);benign=list(store.classes).index("benign")
    manifest={"identity":identity(source,a.dataset),"mode":a.mode,"seeds":list(seeds),"epochs":epochs,"classes":list(store.classes),"target":int(target),"methods":list(METHODS),"schema":2}
    mp=root/"manifest.json"
    if mp.exists():
        if read_json(mp)!=manifest: raise ValueError("Resume manifest mismatch")
    elif any(root.iterdir()): raise ValueError("Nonempty uninitialized output")
    else: write_json(mp,manifest)
    if (root/"sha256.json").exists():
        print(audit(root),flush=True)
        return
    # Remove only known interrupted atomic-write temporary files.
    for p in root.glob("cells/*.part"): p.unlink()
    for name in ("progress.json.part","summary.json.part","sha256.json.part"):
        (root/name).unlink(missing_ok=True)
    rows=[]
    for seed in seeds:
        data,_=prepare(store,splits,seed,target)
        x,y=data["train"]; xv,yv=data["validation"]
        xc,yc=data["calibration"];xt,yt=data["test"]
        for method in METHODS:
            path=root/"cells"/f"{seed}_{method}.json"
            predpath=path.with_suffix(".npz")
            check=path.with_suffix(".sha256.json")
            if check.exists():
                if read_json(check)!={"row":digest(path),"predictions":digest(predpath)}: raise ValueError("Checkpoint mismatch")
                row=read_json(path)
                if (row["seed"],row["method"])!=(seed,method): raise ValueError("Checkpoint key mismatch")
                rows.append(row)
                print("Reused",seed,method,flush=True)
                continue
            candidates=[]
            best=None
            for lr in ((15,31) if method=="hgb" else (.03,.1)):
                infer=fit(x,y,k,method,seed,lr,epochs)
                pred=infer(xv).argmax(1)
                f=float(f1_score(yv.numpy(),pred,labels=list(range(k)),average="macro",zero_division=0))
                r=float(recall_score(yv.numpy(),pred,labels=[target],average="macro",zero_division=0))
                utility=(f+r)/2
                candidates.append({"parameter":lr,"macro_f1":f,"target_recall":r,"utility":utility})
                if best is None or utility>best[0]: best=(utility,lr,infer)
            cal,test=best[2](xc),best[2](xt)
            row={"seed":seed,"method":method,"selected":best[1],"validation":candidates,"metrics":metrics(cal,test,yc.numpy(),yt.numpy(),k,benign,target)}
            save_predictions(predpath,cal,test,yc.numpy(),yt.numpy())
            write_json(path,row)
            write_json(check,{"row":digest(path),"predictions":digest(predpath)})
            rows.append(row)
            write_json(root/"progress.json",rows)
            print("Completed",seed,method,flush=True)
    write_json(root/"summary.json",{"rows":rows,"publication_eligible":False})
    write_json(root/"progress.json",rows)
    seal(root);verify(root)
    print(audit(root),flush=True)

if __name__=="__main__": main()

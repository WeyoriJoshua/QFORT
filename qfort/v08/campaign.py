"""Candidate campaign orchestration on a qualified historical feature store."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from qfort.v02.io import write_json,read_json,digest,seal,verify
from qfort.v02.runner import predict
from qfort.v05.evaluation import scores,threshold,evaluate
from .real_qualification import SEEDS,SHARES,COVERAGES,consistent_sample
from .design import specialist_partition,reference_subset,fault_clients
from .qualification import qualify_roles
from .transformed import transform_roles
from .training import train_cell
from .preservation import target_loss

PRIMARY=("fedavg","fltrust_style","qfort_adaptive")
INDEPENDENT={"fedavg","median","geomedian"}

def matrix(seeds=SEEDS,methods=PRIMARY):
    for seed in seeds:
        for share in SHARES:
            for faults in (0,2):
                for method in methods:
                    for coverage in ((0.,) if method in INDEPENDENT else COVERAGES):
                        yield (seed,share,faults,method,coverage)

def operational(cal,test,yc,yt,classes,benign,target):
    a,_,_=scores(cal,benign)
    b,p,attack=scores(test,benign)
    wc,wt=np.ones(len(yc)),np.ones(len(yt))
    out={"raw":evaluate(p,yt,wt,classes,benign,[target],b),
         "target_loss":target_loss(test,yt,target),"operating_points":[]}
    for fpr in (.01,.05):
        t=threshold(a,yc,wc,benign,fpr)
        v=evaluate(np.where(b>t["threshold"],attack,benign),yt,wt,classes,benign,[target])
        out["operating_points"].append({"calibration":t,"test":v})
    return out

def prepare(store,splits,seed,target):
    k=len(store.classes)
    pairs={"train":consistent_sample(store.hist,splits["train"],[100 if c==target else 1000 for c in range(k)],seed),
           "reference":consistent_sample(store.hist,splits["reference"],[40 if c==target else 100 for c in range(k)],seed+10000)}
    # Fixed holdout samples across training seeds, capped uniformly within class.
    for role in ("validation","calibration","test"):
        ids=np.asarray(splits[role])
        h=store.hist[ids]
        pure=np.count_nonzero(h,axis=1)==1
        caps=np.minimum(4096,np.count_nonzero(h[pure],axis=0))
        if (caps==0).any():
            raise ValueError("Unsupported holdout class: "+role)
        pairs[role]=consistent_sample(store.hist,ids,caps,202608)
    # Group indices are globally defined by the store.
    all_ids=np.concatenate([v[:,0] for v in pairs.values()])
    if len(np.unique(all_ids))!=len(all_ids):
        raise ValueError("Group overlap")
    z,_=transform_roles({r:store.x[p[:,0]] for r,p in pairs.items()})
    return {r:(torch.from_numpy(z[r]),torch.as_tensor(p[:,1],dtype=torch.long)) for r,p in pairs.items()},pairs

def run(store,splits,out,identity,seeds=SEEDS,methods=PRIMARY,rounds=25):
    """identity must bind source, code and environment; caller verifies provenance."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    k=len(store.classes);benign=list(store.classes).index("benign")
    h=store.hist[splits["train"]]
    pure=np.count_nonzero(h,axis=1)==1
    counts=np.count_nonzero(h[pure],axis=0)
    target=min((c for c in range(k) if c!=benign),key=lambda c:(counts[c],c))
    keys=list(matrix(seeds,methods))
    manifest={"identity":identity,"classes":list(store.classes),"target":int(target),
              "rounds":rounds,"lr":.03,"keys":[list(key) for key in keys]}
    mp=out/"manifest.json"
    if mp.exists():
        if read_json(mp)!=manifest:
            raise ValueError("Resume manifest mismatch")
    elif any(out.iterdir()):
        raise ValueError("Nonempty uninitialized output")
    else:
        write_json(mp,manifest)
    if (out/"sha256.json").exists():
        verify(out)
        return read_json(out/"summary.json")
    rows=[];last=None
    for i,key in enumerate(keys):
        seed,share,nfault,method,coverage=key
        if seed!=last:
            data,pairs=prepare(store,splits,seed,target)
            last=seed
        x,y=data["train"];xr,yr=data["reference"]
        pools,counts=specialist_partition(y.numpy(),target,share,seed)
        ref=reference_subset(yr.numpy(),target,300,40,coverage,seed+20000)
        faults=fault_clients(10,nfault,0,seed)
        path=out/"cells"/f"{i:05d}.json"
        checksum=path.with_suffix(".sha256.json")
        if path.exists() and checksum.exists():
            if read_json(checksum)!={"cell":digest(path),"predictions":digest(path.with_suffix(".npz"))}:
                raise ValueError("Checkpoint digest mismatch")
            row=read_json(path)
            if row["key"]!=list(key):
                raise ValueError("Checkpoint key mismatch")
        else:
            model,trace=train_cell(x,y,pools,xr[ref],yr[ref],*data["validation"],target,k,faults,method,seed,rounds=rounds)
            xc,yc=data["calibration"];xt,yt=data["test"]
            cal,test=predict(model,xc).numpy(),predict(model,xt).numpy()
            metrics=operational(cal,test,yc.numpy(),yt.numpy(),k,benign,target)
            from .predictions import save_predictions
            save_predictions(path.with_suffix(".npz"),cal,test,yc.numpy(),yt.numpy())
            row={"key":list(key),"metrics":metrics,"trace":trace,"target_counts":counts.tolist(),
                 "reference_counts":torch.bincount(yr[ref],minlength=k).tolist(),"fault_clients":faults.tolist()}
            write_json(path,row);write_json(checksum,{"cell":digest(path),"predictions":digest(path.with_suffix(".npz"))})
        rows.append({"key":list(key),"metrics":row["metrics"]})
        print(f"Completed {i+1}/{len(keys)} {key}",flush=True)
    summary={"distinct_cells":len(rows),"rows":rows,"reference_independent_reuse":sorted(INDEPENDENT.intersection(methods))}
    write_json(out/"summary.json",summary);seal(out);verify(out)
    return summary

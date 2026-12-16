"""Integrated development benchmark. Final test is evaluated once per run."""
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
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score
from torch import nn

from . import __version__
from .aggregate import aggregate, reference_weights, representation_pair
from .data import REGISTRY, verified_path
from .models import Detector
from .partition import FEATURES, concentration, partition, prepare


PROFILES = {
    "smoke": dict(seeds=[17], clients=4, rounds=2, cap=100,
                  conditions=[(1.,1,False,0), (1.,4,True,1)]),
    "development": dict(seeds=[17,29,43], clients=10, rounds=15, cap=600,
                  conditions=[(math.inf,10,False,0),(.5,10,False,0),
                              (.5,2,False,0),(.5,2,True,0),
                              (.5,2,False,2),(.5,2,True,2)]),
}


def synthetic(seed):
    rng = np.random.default_rng(seed)
    labels = np.repeat(["benign","attack_a","attack_b","rare"], [500,300,180,80])
    x = rng.normal(size=(len(labels),len(FEATURES)))
    x[:,0] += np.repeat([0,1,2,3], [500,300,180,80])
    return pd.DataFrame(x,columns=FEATURES).assign(Attack=labels,Label=(labels!="benign").astype(int))


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(chunk) for chunk in x.split(128)])


def train(model, x, y, ids, seed):
    model.train()
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=.03)
    for batch in torch.as_tensor(ids)[torch.randperm(len(ids),generator=generator)].split(64):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
        loss.backward()
        opt.step()
    return snapshot(model)


def scores(logits, y, rare, classes):
    pred = logits.argmax(1).numpy()
    y = y.numpy()
    labels = list(range(classes))
    return dict(macro_f1=float(f1_score(y,pred,labels=labels,average="macro",zero_division=0)),
                mcc=float(matthews_corrcoef(y,pred)),
                rare_recall=float(recall_score(y,pred,labels=[rare],average="macro",zero_division=0)))


def commit():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    profile = PROFILES[args.profile]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    if args.synthetic:
        frame = synthetic(2026)
        provenance = {"dataset":"synthetic", "publication_eligible":False}
    else:
        path, provenance = verified_path(args.dataset)
        # Full-table loading is deliberate for conflict-aware grouping. Large corpora may need an out-of-core backend.
        frame = pd.read_csv(path,usecols=FEATURES+["Attack","Label"])
    manifest = dict(version=__version__, commit=commit(), python=platform.python_version(),
                    torch=torch.__version__, profile=args.profile, source=provenance,
                    models=args.models, methods=args.methods, publication_eligible=False)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
    result_path = out/"metrics.jsonl"
    for seed in profile["seeds"]:
        z, y_np, train_ids, ref, test, classes, audit = prepare(frame,seed,profile["cap"])
        x, y = torch.from_numpy(z), torch.from_numpy(y_np)
        rare = min((c for c in range(len(classes)) if classes[c]!="benign"),
                   key=lambda c: int((y_np[train_ids]==c).sum()))
        for cell,(alpha,holders,missing,faults) in enumerate(profile["conditions"]):
            pools, designated = partition(train_ids,y_np,profile["clients"],alpha,rare,holders,seed)
            ref_ids = ref[y_np[ref]!=rare] if missing else ref
            # Controlled non-adaptive fault clients selected independently of private labels.
            fault_ids = set(np.random.default_rng(seed+cell).choice(len(pools),size=faults,replace=False).tolist())
            cell_dir = out/f"seed_{seed}_cell_{cell}"
            cell_dir.mkdir()
            np.savez_compressed(cell_dir/"partition.npz", train=train_ids, reference=ref_ids, test=test,
                                **{f"client_{k}":p for k,p in enumerate(pools)})
            (cell_dir/"audit.json").write_text(json.dumps(dict(audit,rare=classes[rare],
                designated=designated.tolist(), fault_ids=sorted(fault_ids), alpha=str(alpha),
                missing_reference=missing, concentration=concentration(pools,y_np,rare)),indent=2))
            for kind in args.models.split(","):
                for method in args.methods.split(","):
                    if method=="circular" and kind=="mlp":
                        continue
                    start=time.perf_counter()
                    torch.manual_seed(seed)
                    model=Detector(x.shape[1],len(classes),kind)
                    base=snapshot(model)
                    trajectory=[]
                    for rnd in range(profile["rounds"]):
                        model.load_state_dict(base)
                        ref_loss=nn.functional.cross_entropy(predict(model,x[ref_ids]),y[ref_ids]).item()
                        states,utilities=[],[]
                        for k,ids in enumerate(pools):
                            model.load_state_dict(base)
                            state=train(model,x,y,ids,seed+1009*rnd+k)
                            if k in fault_ids:
                                # Synthetic integrity fault: submit stale global state.
                                state={key:v.clone() for key,v in base.items()}
                            model.load_state_dict(state)
                            utility=ref_loss-nn.functional.cross_entropy(predict(model,x[ref_ids]),y[ref_ids]).item()
                            states.append(state)
                            utilities.append(utility)
                        weights=[len(p) for p in pools]
                        if method=="reference":
                            weights=reference_weights(utilities,weights)
                        updated=aggregate(states,base,weights,method)
                        model.load_state_dict(updated)
                        normal=predict(model,x[ref_ids])
                        divergence=None
                        if kind!="mlp":
                            transformed=aggregate(representation_pair(states),base,weights,method)
                            model.load_state_dict(transformed)
                            divergence=float((predict(model,x[ref_ids])-normal).abs().max())
                        trajectory.append(dict(round=rnd+1,ref_loss=float(nn.functional.cross_entropy(normal,y[ref_ids])),
                                               representation_max_logit_delta=divergence))
                        base=updated
                    model.load_state_dict(base)
                    row=dict(seed=seed,cell=cell,model=kind,method=method,rare_class=classes[rare],
                             missing_reference=missing,faults=faults,holders=holders,
                             concentration=concentration(pools,y_np,rare),seconds=time.perf_counter()-start,
                             parameters=sum(p.numel() for p in model.parameters()),
                             **scores(predict(model,x[test]),y[test],rare,len(classes)))
                    with result_path.open("a") as f:
                        f.write(json.dumps(row,allow_nan=False)+"\n")
                    (cell_dir/f"{kind}_{method}_trajectory.json").write_text(json.dumps(trajectory,indent=2))
                    print(json.dumps(row),flush=True)
    pd.read_json(result_path,lines=True).to_csv(out/"metrics.csv",index=False)
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file()}
    (out/"sha256.json").write_text(json.dumps(hashes,indent=2))


def main():
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic",action="store_true")
    source.add_argument("--dataset",choices=REGISTRY)
    p.add_argument("--profile",choices=PROFILES,default="smoke")
    p.add_argument("--models",default="mlp,periodic")
    p.add_argument("--methods",default="fedavg,median,circular,reference")
    p.add_argument("--out",required=True)
    args=p.parse_args()
    if args.synthetic and args.profile!="smoke":
        p.error("Synthetic data are for smoke tests only")
    run(args)


if __name__=="__main__":
    main()

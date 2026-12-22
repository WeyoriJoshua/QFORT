"""Data-only feasibility audit; no training or performance evaluation."""
import argparse
import json
import numpy as np
from .design import specialist_partition, reference_subset
from .diagnostics import concentration

SEEDS=(101,103,107,109,113,127,131,137,139,149)
SHARES=(.1,.4,.7,1.)
COVERAGES=(0,.25,.5,1.)


def consistent_sample(hist, ids, caps, seed):
    """Uniform distinct consistent groups per class, no flow replication."""
    rng=np.random.default_rng(seed)
    ids=np.asarray(ids)
    h=hist[ids]
    pure=np.count_nonzero(h,axis=1)==1
    parts=[]
    for c,cap in enumerate(caps):
        eligible=ids[pure & (h[:,c]>0)]
        if len(eligible)<cap:
            raise ValueError(f"Class {c}: {len(eligible)} consistent groups < required {cap}")
        picked=rng.choice(eligible,cap,replace=False)
        parts.append(np.column_stack((picked,np.full(cap,c,dtype=int))))
    return rng.permutation(np.concatenate(parts))


def qualify(store,splits):
    """Candidate design: consistent-group estimand, target rarest training group class."""
    classes=store.classes
    k=len(classes)
    counts={}
    for role,ids in splits.items():
        h=store.hist[ids]
        pure=np.count_nonzero(h,axis=1)==1
        counts[role]=np.count_nonzero(h[pure],axis=0).tolist()
    candidates=[c for c in range(k) if classes[c]!="benign"]
    target=min(candidates,key=lambda c:(counts["train"][c],c))
    # Prospective feasibility rule: 100 target, 1000 per other class.
    # Reference candidate pool: 40 target, 100 per other class.
    train_caps=[100 if c==target else 1000 for c in range(k)]
    ref_caps=[40 if c==target else 100 for c in range(k)]
    report={"classes":classes,"target":classes[target],"consistent_group_counts":counts,
            "train_caps":train_caps,"reference_caps":ref_caps,"reference_budget":300,
            "estimand":"uniform consistent feature groups; excludes conflicting groups",
            "seeds":list(SEEDS),"designs":[],"eligible":False}
    try:
        for seed in SEEDS:
            train=consistent_sample(store.hist,splits["train"],train_caps,seed)
            ref=consistent_sample(store.hist,splits["reference"],ref_caps,seed+10000)
            # Check model-input equality after float32 conversion on sampled train/ref.
            # Full scaled holdout equality audit is still required in the runner.
            features=np.asarray(store.x[np.r_[train[:,0],ref[:,0]]],dtype=np.float32)
            if not np.isfinite(features).all() or len(np.unique(features,axis=0))!=len(features):
                raise ValueError("Sampled train/reference float32 feature collision")
            for share in SHARES:
                pools,n=specialist_partition(train[:,1],target,share,seed)
                report["designs"].append({"seed":seed,"share":share,"kci":concentration(n),
                    "target_counts":n.tolist(),"client_sizes":[len(p) for p in pools]})
            for coverage in COVERAGES:
                ids=reference_subset(ref[:,1],target,300,40,coverage,seed+20000)
                if len(ids)!=300:
                    raise AssertionError("Reference budget")
        report["eligible"]=True
    except ValueError as e:
        report["blocker"]=str(e)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["nf_bot_v2","ciciot2023"],required=True)
    p.add_argument("--csv-dir")
    p.add_argument("--cache")
    a=p.parse_args()
    from qfort.v05.data import outer_split
    if a.dataset=="nf_bot_v2":
        from qfort.v05.data import load_store
        from qfort.v06.protocol import validate_store,HOLDOUT_SEED
        store,source=load_store(a.dataset)
        validate_store(store,source)
    else:
        if not a.csv_dir or not a.cache:
            p.error("CICIoT2023 requires --csv-dir and --cache")
        from qfort.v07.data import source_files, fingerprint_source, load_store, validate_headers, identify_layout
        from qfort.v07.protocol import HOLDOUT_SEED
        paths=source_files(a.csv_dir)
        validate_headers(paths,identify_layout(paths))
        source=fingerprint_source(paths)
        store=load_store(paths,source,"rich",a.cache)
    report=qualify(store,outer_split(store,seed=HOLDOUT_SEED))
    print(json.dumps(report,allow_nan=False))
    if not report["eligible"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

"""Exact disk-backed feature grouping, fixed external holdout and sampling.

Only selected numeric features enter grouping. The cache is local, checksum
sealed and contains sensitive dataset-derived features: never publish it.
"""
import argparse
import hashlib
import json
import math
import sqlite3
import tempfile
from dataclasses import dataclass
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from qfort.data import verified_path
from qfort.partition import FEATURES
from qfort.v02.data import client_pools
from qfort.v02.io import write_json, read_json, seal, verify

EXTERNAL=("nf_ton_v2","nf_cic_v2")
HOLDOUT_SEED=202701
SPLITS=("train","validation","reference","calibration","test")
PROPORTIONS=np.array([.55,.10,.10,.10,.15])
PROFILE=dict(seeds=[101,103,107,109,113],clients=10,rounds=25,epochs=1,central_epochs=20,
             caps=dict(train=1200,validation=300,reference=300,test=300),population_cap=2048)
SMOKE=dict(seeds=[101],clients=4,rounds=2,epochs=1,central_epochs=2,
           caps=dict(train=100,validation=40,reference=40,test=40),population_cap=80)


@dataclass
class Store:
    x: np.ndarray
    y: np.ndarray
    count: np.ndarray
    classes: list
    audit: dict


def fingerprint(a):
    return hashlib.sha256(np.asarray(a,dtype="<i8").tobytes()).hexdigest()


def write_cache(csv_path,source,target,chunksize=100000):
    """Chunked grouping via a BLOB primary key; no approximate hash collisions."""
    with tempfile.TemporaryDirectory(prefix="v04_build_",dir=target.parent) as temp:
        work=Path(temp); db=work/"groups.sqlite"; result=work/"sealed";result.mkdir()
        raw_counts={}; total=0
        with closing(sqlite3.connect(db)) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE g (feature BLOB NOT NULL, label TEXT NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(feature,label)) WITHOUT ROWID")
            for frame in pd.read_csv(csv_path,usecols=FEATURES+["Attack","Label"],
                                     dtype={k:"float64" for k in FEATURES},chunksize=chunksize):
                if frame["Attack"].isna().any():
                    raise ValueError("Missing attack labels")
                y=frame["Attack"].astype(str).str.strip().str.lower()
                binary=pd.to_numeric(frame["Label"],errors="raise")
                if not binary.isin([0,1]).all() or not ((binary==0)==(y=="benign")).all():
                    raise ValueError("Inconsistent binary/attack labels")
                x=frame[FEATURES].to_numpy(dtype=np.float64,copy=True)
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite input features")
                x[x==0]=0. # canonicalize signed zero
                for label,n in y.value_counts().items():
                    raw_counts[label]=raw_counts.get(label,0)+int(n)
                total+=len(frame)
                g=pd.DataFrame(x,columns=FEATURES).assign(target=y.to_numpy()).groupby(
                    FEATURES+["target"],sort=False,dropna=False).size().reset_index(name="n")
                rows=g[FEATURES].to_numpy(dtype="<f8")
                con.executemany("INSERT INTO g VALUES (?,?,?) ON CONFLICT(feature,label) DO UPDATE SET n=n+excluded.n",
                    ((r.tobytes(),str(label),int(n)) for r,label,n in zip(rows,g.target,g.n)))
                con.commit()
                if total%1000000==0:
                    print(f"Grouped {total:,} input rows",flush=True)
            require_rows=source["rows_observed"]
            if total!=require_rows:
                raise ValueError(f"Imported row count changed: {total} vs {require_rows}")
            unique=int(con.execute("SELECT COUNT(*) FROM (SELECT feature FROM g GROUP BY feature HAVING COUNT(*)=1)").fetchone()[0])
            classes=sorted(raw_counts);class_map={v:k for k,v in enumerate(classes)}
            features=np.lib.format.open_memmap(result/"features.npy",mode="w+",dtype="<f8",shape=(unique,len(FEATURES)))
            labels=np.lib.format.open_memmap(result/"labels.npy",mode="w+",dtype="<i4",shape=(unique,))
            counts=np.lib.format.open_memmap(result/"counts.npy",mode="w+",dtype="<i8",shape=(unique,))
            conflicts={k:0 for k in classes};consistent={k:0 for k in classes};groups={k:0 for k in classes}
            i=0
            def consume(rows):
                nonlocal i
                if len(rows)==1:
                    key,label,n=rows[0]
                    features[i]=np.frombuffer(key,dtype="<f8")
                    labels[i]=class_map[label];counts[i]=n;i+=1
                    consistent[label]+=n;groups[label]+=1
                else:
                    for _,label,n in rows:
                        conflicts[label]+=n
            # Exact keys ordered across chunks, including contradictory labels.
            bucket=[];previous=None
            for key,label,n in con.execute("SELECT feature,label,n FROM g ORDER BY feature,label"):
                if previous is not None and key!=previous:
                    consume(bucket);bucket=[]
                bucket.append((key,label,int(n)));previous=key
            if bucket:
                consume(bucket)
            if i!=unique or sum(consistent.values())+sum(conflicts.values())!=total:
                raise ArithmeticError("Group accounting mismatch")
            for a in (features,labels,counts):a.flush()
            del a,features,labels,counts
        audit=dict(raw_rows=total,raw_class_counts=raw_counts,consistent_rows=sum(consistent.values()),
                   conflicting_rows=sum(conflicts.values()),conflicting_class_counts=conflicts,
                   consistent_class_counts=consistent,unique_consistent_groups=unique,
                   unique_groups_by_class=groups,classes=classes,features=FEATURES,
                   source_sha256=source["observed_sha256"],group_order="float64_le_blob_v1")
        write_json(result/"audit.json",audit);seal(result)
        result.rename(target)


def load_store(dataset):
    path,source=verified_path(dataset);source=dict(source);source.pop("direct_url",None)
    cache=Path("data/cache");cache.mkdir(parents=True,exist_ok=True)
    target=cache/f"v04_{dataset}_{source['observed_sha256']}"
    if not target.exists():
        write_cache(path,source,target)
    verify(target);audit=read_json(target/"audit.json")
    if audit["source_sha256"]!=source["observed_sha256"] or audit["features"]!=FEATURES:
        raise ValueError("Cache provenance mismatch")
    store=Store(np.load(target/"features.npy",mmap_mode="r",allow_pickle=False),
                np.load(target/"labels.npy",mmap_mode="r",allow_pickle=False),
                np.load(target/"counts.npy",mmap_mode="r",allow_pickle=False),audit["classes"],audit)
    return store,source


def synthetic_store():
    rng=np.random.default_rng(202701)
    labels=np.repeat(np.arange(4),[300,230,180,100])
    features=rng.normal(size=(len(labels),len(FEATURES)))+labels[:,None]*.2
    counts=rng.integers(1,4,len(labels))
    classes=["benign","attack_a","attack_b","rare"]
    return Store(features,labels,counts,classes,{"synthetic":True})


def outer_split(store,seed=HOLDOUT_SEED):
    """One fixed outer holdout for all training seeds and every model."""
    result={k:[] for k in SPLITS}
    for c,label in enumerate(store.classes):
        ids=np.flatnonzero(store.y==c)
        if len(ids)<5:
            raise ValueError(f"Dataset unqualified: {label} has {len(ids)} distinct consistent groups; need >=5")
        ids=np.random.default_rng(seed+c).permutation(ids)
        raw=(len(ids)-5)*PROPORTIONS; ns=np.floor(raw).astype(int)+1
        leftover=len(ids)-int(ns.sum())
        for j in np.argsort(-(raw-np.floor(raw)),kind="stable")[:leftover]:ns[j]+=1
        chunks=np.split(ids,np.cumsum(ns)[:-1])
        for name,part in zip(SPLITS,chunks):result[name].append(part)
    result={k:np.sort(np.concatenate(v)) for k,v in result.items()}
    if len(np.unique(np.concatenate(list(result.values()))))!=len(store.y):
        raise ValueError("Outer split overlap or omission")
    return result


def capped_sample(store,ids,cap,seed,multiplicity=True):
    rng=np.random.default_rng(seed); chosen=[]
    for c in range(len(store.classes)):
        candidates=ids[store.y[ids]==c]
        if len(candidates)>cap:
            candidates=rng.choice(candidates,cap,replace=False)
        if multiplicity:
            counts=store.count[candidates]
            remaining=min(cap-len(candidates),int((counts-1).sum()))
            extra=rng.multivariate_hypergeometric(counts-1,remaining) if remaining else np.zeros(len(candidates),dtype=int)
            candidates=np.repeat(candidates,1+extra)
        chosen.append(candidates)
    return rng.permutation(np.concatenate(chosen))


def population_sample(store,ids,cap,seed):
    """Take heavy groups with certainty, sample rest uniformly, use HT weights.

    The result is exact if every group is selected. Otherwise prevalence metrics
    are design-weighted estimates, not a full census or distribution-free bound.
    """
    if cap<2:
        raise ValueError("Population cap must be at least 2")
    rng=np.random.default_rng(seed);selected=[];weights=[];audit=[]
    for c,label in enumerate(store.classes):
        all_ids=ids[store.y[ids]==c];n=len(all_ids)
        if n<=cap:
            ids_c=all_ids;w=store.count[ids_c].astype(float); certainty=n
        else:
            order=np.lexsort((all_ids,-store.count[all_ids]))
            certainty=max(1,cap//5)
            heavy=all_ids[order[:certainty]];rest=all_ids[order[certainty:]]
            sample=rng.choice(rest,cap-certainty,replace=False)
            ids_c=np.concatenate((heavy,sample))
            w=np.concatenate((store.count[heavy].astype(float),
                              store.count[sample]*(len(rest)/len(sample))))
        selected.extend(ids_c);weights.extend(w)
        audit.append(dict(label=label,population_groups=n,population_rows=int(store.count[all_ids].sum()),
                          selected_groups=len(ids_c),certainty_groups=certainty,
                          estimated_rows=float(w.sum()),exact=bool(n<=cap)))
    return np.asarray(selected,dtype=np.int64),np.asarray(weights,dtype=np.float64),audit


def matched_reference(store,reference,target,seed):
    rng=np.random.default_rng(seed)
    target_ids=reference[store.y[reference]==target];other=reference[store.y[reference]!=target]
    removable=[]
    for c in np.unique(store.y[other]):
        group=rng.permutation(other[store.y[other]==c])
        removable.extend(group[3:].tolist())
    if len(removable)<len(target_ids):
        raise ValueError("Equal-budget reference mask unqualified")
    drop=rng.choice(removable,len(target_ids),replace=False)
    return np.setdiff1d(reference,drop),other


def seed_design(store,splits,seed,profile):
    from sklearn.preprocessing import StandardScaler
    train=capped_sample(store,splits["train"],profile["caps"]["train"],seed+1)
    val=capped_sample(store,splits["validation"],profile["caps"]["validation"],seed+2)
    ref=capped_sample(store,splits["reference"],profile["caps"]["reference"],seed+3,False)
    labels=store.y[train];classes=len(store.classes);benign=store.classes.index("benign")
    eligible=list(i for i in range(classes) if i!=benign)
    train_rows=np.bincount(store.y[splits["train"]],weights=store.count[splits["train"]],minlength=classes)
    rare=sorted(eligible,key=lambda c:(train_rows[c],store.classes[c]))[:min(3,len(eligible))]
    target_candidates=sorted(eligible,key=lambda c:(train_rows[c],store.classes[c]))
    target=next((c for c in target_candidates if len(np.unique(train[labels==c]))>=profile["clients"]
                 and (store.y[ref]==c).sum()>=3),None)
    if target is None:
        raise ValueError("No eligible attack class for matched target concentration/reference design")
    full,missing=matched_reference(store,ref,target,seed+4)
    n=profile["clients"]
    iid,hi=client_pools(train,labels,n,math.inf,target,n,seed+10)
    non,hj=client_pools(train,labels,n,.5,target,n,seed+11)
    conc,hk=client_pools(train,labels,n,.5,target,2,seed+11)
    if any(not np.array_equal(a[labels[a]!=target],b[labels[b]!=target]) for a,b in zip(non,conc)):
        raise ValueError("Non-target allocation drift")
    order=np.random.default_rng(seed+30).permutation(n)
    faults=sorted(order[:max(1,n//5)].tolist());more=sorted(order[:max(1,2*n//5)].tolist())
    # Same client allocation, reference budget and fault roles in matched cells.
    specs=[
      ("iid_clean",iid,hi,full,[],"none",False),
      ("non_iid_clean",non,hj,full,[],"none",False),
      ("concentrated_clean",conc,hk,full,[],"none",False),
      ("concentrated_missing",conc,hk,missing,[],"none",False),
      ("stale_full",conc,hk,full,faults,"stale",False),
      ("stale_missing",conc,hk,missing,faults,"stale",False),
      ("reverse_full",conc,hk,full,faults,"reverse",False),
      ("reverse_missing",conc,hk,missing,faults,"reverse",False),
      ("reference_empty",conc,hk,np.array([],dtype=np.int64),[],"none",False),
      ("representation_shift",conc,hk,full,[],"none",True),
      ("noise_40_missing",conc,hk,missing,more,"noise",False)]
    if profile["rounds"]==2:
        specs=[s for s in specs if s[0] in {"concentrated_clean","stale_missing","reference_empty","representation_shift","noise_40_missing"}]
    scaler=StandardScaler().fit(store.x[train])
    audit=dict(seed=seed,classes=store.classes,rare_targets=rare,concentrated_target=int(target),
               selected_train=fingerprint(train),selected_validation=fingerprint(val),selected_reference=fingerprint(ref),
               scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
               train_sample_rows=np.bincount(labels,minlength=classes).tolist())
    return train,val,rare,int(target),specs,scaler,audit


def qualify(store,profile):
    splits=outer_split(store)
    for seed in profile["seeds"]:
        seed_design(store,splits,seed,profile)
    return dict(classes=store.classes,split_groups={k:len(v) for k,v in splits.items()},
                split_sha256={k:fingerprint(v) for k,v in splits.items()},
                dataset_qualified=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=EXTERNAL)
    args=p.parse_args()
    store,source=load_store(args.dataset)
    print(json.dumps(dict(source=source,group_audit=store.audit,qualification=qualify(store,PROFILE)),indent=2))


if __name__=="__main__":
    main()

"""Conflict-inclusive feature groups, mass-aware splitting and paired client plans.

Each feature vector has a label histogram. The full group is always assigned
to one outer partition and, for a given seed, one federated client. No labels
are discarded merely because identical selected features have different labels.
The local cache contains data-derived features and must not be published.
"""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

from qfort.data import verified_path
from qfort.partition import FEATURES
from qfort.v02.io import digest, read_json, seal, verify, write_json
from qfort.v04.data import EXTERNAL, SPLITS, PROPORTIONS, fingerprint

HOLDOUT_SEED = 202702
SCENARIOS = ("non_iid_clean", "concentrated_clean", "concentrated_missing",
             "reverse_missing", "noise_40_missing")
PROFILE = dict(seeds=[101,103,107,109,113], clients=10, rounds=25, epochs=1,
               central_epochs=20, caps=dict(train=1200,validation=300,reference=300,test=300),
               population_cap=2048)
SMOKE = dict(seeds=[101],clients=4,rounds=2,epochs=1,central_epochs=2,
             caps=dict(train=100,validation=40,reference=40,test=40),population_cap=80)


@dataclass
class Store:
    x: np.ndarray
    hist: np.ndarray
    classes: list
    audit: dict


def write_cache(csv_path,source,target,chunksize=100000):
    """Group exact parsed float64 features, preserving every class multiplicity."""
    target=Path(target)
    with tempfile.TemporaryDirectory(prefix="v05_build_",dir=target.parent) as temp:
        folder=Path(temp);result=folder/"sealed";result.mkdir()
        raw_counts={};total=0
        with closing(sqlite3.connect(folder/"groups.sqlite")) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE g(feature BLOB NOT NULL,label TEXT NOT NULL,n INTEGER NOT NULL,PRIMARY KEY(feature,label)) WITHOUT ROWID")
            for chunk in pd.read_csv(csv_path,usecols=FEATURES+["Attack","Label"],
                                     dtype={k:"float64" for k in FEATURES},chunksize=chunksize):
                if chunk["Attack"].isna().any():
                    raise ValueError("Missing attack labels")
                labels=chunk["Attack"].astype(str).str.strip().str.lower()
                binary=pd.to_numeric(chunk["Label"],errors="raise")
                if (labels=="").any() or not binary.isin([0,1]).all() or not ((binary==0)==(labels=="benign")).all():
                    raise ValueError("Invalid labels")
                x=chunk[FEATURES].to_numpy(dtype=np.float64,copy=True)
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite features")
                x[x==0]=0.
                for label,count in labels.value_counts().items():
                    raw_counts[label]=raw_counts.get(label,0)+int(count)
                total+=len(chunk)
                grouped=pd.DataFrame(x,columns=FEATURES).assign(target=labels.to_numpy()).groupby(
                    FEATURES+["target"],sort=False,dropna=False).size().reset_index(name="n")
                keys=grouped[FEATURES].to_numpy(dtype="<f8")
                con.executemany("INSERT INTO g VALUES(?,?,?) ON CONFLICT(feature,label) DO UPDATE SET n=n+excluded.n",
                                ((x.tobytes(),str(y),int(n)) for x,y,n in zip(keys,grouped.target,grouped.n)))
                con.commit()
                if total%1000000==0:
                    print(f"Grouped {total:,} rows",flush=True)
            if total!=source["rows_observed"]:
                raise ValueError("Imported row count changed")
            classes=sorted(raw_counts)
            if "benign" not in classes or len(classes)<2:
                raise ValueError("Expected benign and attack classes")
            groups=int(con.execute("SELECT COUNT(*) FROM (SELECT feature FROM g GROUP BY feature)").fetchone()[0])
            cmap={label:i for i,label in enumerate(classes)}
            x=np.lib.format.open_memmap(result/"features.npy",mode="w+",dtype="<f8",shape=(groups,len(FEATURES)))
            hist=np.lib.format.open_memmap(result/"histograms.npy",mode="w+",dtype="<i8",shape=(groups,len(classes)))
            previous=None;counts=np.zeros(len(classes),dtype=np.int64);i=0
            def consume(key,counts):
                nonlocal i
                x[i]=np.frombuffer(key,dtype="<f8");hist[i]=counts;i+=1
            for key,label,n in con.execute("SELECT feature,label,n FROM g ORDER BY feature,label"):
                if previous is not None and key!=previous:
                    consume(previous,counts);counts.fill(0)
                counts[cmap[label]]=n;previous=key
            if previous is not None:
                consume(previous,counts)
            if i!=groups or int(hist.sum())!=total:
                raise ArithmeticError("Group accounting failure")
            audit=histogram_audit(hist,classes)
            if audit["class_rows"]!=raw_counts:
                raise ArithmeticError("Class accounting failure")
            x.flush();hist.flush();del x,hist
        audit.update(features=FEATURES,source_sha256=source["observed_sha256"],group_order="float64_le_blob_v1",raw_rows=total)
        write_json(result/"audit.json",audit);seal(result);result.rename(target)


def histogram_audit(hist,classes):
    """Exact finite-population ambiguity from an observed feature histogram."""
    counts=hist.sum(1);mixed=np.count_nonzero(hist,axis=1)>1
    total=int(counts.sum());benign=classes.index("benign")
    if total<=0:
        raise ValueError("Empty group histogram")
    best=int(hist.max(1).sum())
    binary_best=int(np.maximum(hist[:,benign],counts-hist[:,benign]).sum())
    return dict(groups=len(hist),rows=total,ambiguous_groups=int(mixed.sum()),
                ambiguous_rows=int(counts[mixed].sum()),class_rows=dict(zip(classes,hist.sum(0).tolist())),
                conflicting_class_rows=dict(zip(classes,hist[mixed].sum(0).tolist())),
                class_groups=dict(zip(classes,np.count_nonzero(hist,axis=0).tolist())),
                empirical_multiclass_accuracy_ceiling=best/total,
                empirical_binary_accuracy_ceiling=binary_best/total)


def load_store(dataset):
    path,source=verified_path(dataset);source=dict(source);source.pop("direct_url",None)
    cache=Path("data/cache");cache.mkdir(parents=True,exist_ok=True)
    target=cache/f"v05_{dataset}_{source['observed_sha256']}"
    if not target.exists():
        write_cache(path,source,target)
    verify(target);audit=read_json(target/"audit.json")
    if audit["source_sha256"]!=source["observed_sha256"] or audit["features"]!=FEATURES:
        raise ValueError("Cache provenance mismatch")
    # If the previous local cache is available, independently reconcile its
    # excluded rows with the new inclusive accounting; never require v04 data.
    previous=cache/f"v04_{dataset}_{source['observed_sha256']}"
    if previous.exists():
        old_path=previous/"audit.json"
        if digest(old_path)!=read_json(previous/"sha256.json")["audit.json"]:
            raise ValueError("Previous data audit checksum mismatch")
        old=read_json(old_path)
        if (old["source_sha256"]!=source["observed_sha256"] or old["raw_rows"]!=audit["rows"] or
            old["conflicting_rows"]!=audit["ambiguous_rows"] or old["raw_class_counts"]!=audit["class_rows"] or
            old["conflicting_class_counts"]!=audit["conflicting_class_rows"] or
            old["unique_consistent_groups"]!=audit["groups"]-audit["ambiguous_groups"]):
            raise ValueError("v04/v05 feature-group accounting mismatch")
        audit["v04_accounting_crosscheck"]="matched"
    else:
        audit["v04_accounting_crosscheck"]="previous local cache unavailable"
    classes=sorted(audit["class_rows"])
    return Store(np.load(target/"features.npy",mmap_mode="r",allow_pickle=False),
                 np.load(target/"histograms.npy",mmap_mode="r",allow_pickle=False),classes,audit),source


def synthetic_store():
    rng=np.random.default_rng(202702);classes=["attack_a","attack_b","benign","rare"]
    labels=np.repeat(np.arange(4),[230,180,300,100])
    hist=np.zeros((len(labels),4),dtype=np.int64)
    hist[np.arange(len(labels)),labels]=rng.integers(1,6,len(labels))
    ids=rng.choice(len(labels),100,replace=False)
    hist[ids,(labels[ids]+1)%4]+=1
    x=rng.normal(size=(len(labels),len(FEATURES)))+.2*labels[:,None]
    return Store(x,hist,classes,histogram_audit(hist,classes))


def quotas(n):
    """Group-count quotas; reserve a group per split where possible."""
    reserve=1 if n>=len(SPLITS) else 0
    raw=(n-reserve*len(SPLITS))*PROPORTIONS
    q=np.floor(raw).astype(int)+reserve
    q[np.argsort(-(raw-np.floor(raw)),kind="stable")[:n-int(q.sum())]]+=1
    return q


def outer_split(store,seed=HOLDOUT_SEED):
    """Dominant-label stratification; assign heavy groups by flow-mass deficit.

    Top 2048 groups of each dominant class are assigned greedily to minimize
    incremental squared class-mass deviation, subject to group-count quotas.
    Remaining groups are allocated randomly within residual quotas. This is a
    deterministic heuristic, not a claim of equal prevalences or optimality.
    """
    hist=store.hist;dominant=np.argmax(hist,axis=1);mass=hist.sum(1)
    total=hist.sum(0).astype(float)
    if (total<=0).any():
        raise ValueError("Empty original class")
    scale=np.maximum(total,1.)
    goals=PROPORTIONS[:,None]*total[None,:]
    used=np.zeros_like(goals)
    remaining=np.zeros((len(store.classes),len(SPLITS)),dtype=int)
    selected=[];rest=[]
    for c in range(len(store.classes)):
        ids=np.flatnonzero(dominant==c);remaining[c]=quotas(len(ids))
        # Stable ties by group id; only the heaviest groups affect mass optimization.
        order=np.lexsort((ids,-mass[ids]))
        heavy=ids[order[:min(2048,len(ids))]];tail=ids[order[min(2048,len(ids)):]]
        selected.extend(heavy.tolist());rest.append(tail)
    selected=np.asarray(selected,dtype=np.int64)
    selected=selected[np.lexsort((selected,-mass[selected]))]
    owner=np.full(len(hist),-1,dtype=np.int8)
    seed_rng=np.random.default_rng(seed)
    tie_order=seed_rng.permutation(len(SPLITS))
    for i in selected:
        c=dominant[i];allowed=tie_order[remaining[c,tie_order]>0]
        v=hist[i].astype(float)
        delta=np.sum((2*(used[allowed]-goals[allowed])*v+v*v)/(scale*scale),axis=1)
        role=allowed[np.argmin(delta)];owner[i]=role;remaining[c,role]-=1;used[role]+=v
    for c,tail in enumerate(rest):
        ids=seed_rng.permutation(tail);start=0
        for role,n in enumerate(remaining[c]):
            owner[ids[start:start+n]]=role;start+=n
        if start!=len(ids):
            raise ArithmeticError("Residual quota mismatch")
    if (owner<0).any():
        raise ArithmeticError("Unassigned feature group")
    out={k:np.flatnonzero(owner==i) for i,k in enumerate(SPLITS)}
    for k,ids in out.items():
        counts=hist[ids].sum(0)
        if not len(ids) or (counts<=0).any():
            missing=[store.classes[c] for c in np.flatnonzero(counts<=0)]
            raise ValueError(f"Unqualified {k}: missing classes {missing}")
    return out


def class_pairs(store,ids,cap,seed,repeat=True):
    """Stratified capped sample of (group id, class id); groups never split."""
    rng=np.random.default_rng(seed);out=[]
    for c in range(len(store.classes)):
        eligible=ids[store.hist[ids,c]>0]
        if len(eligible)>cap:
            eligible=rng.choice(eligible,cap,replace=False)
        repeats=np.ones(len(eligible),dtype=np.int64)
        if repeat:
            available=store.hist[eligible,c]-1
            extra=min(cap-len(eligible),int(available.sum()))
            if extra:
                repeats+=rng.multivariate_hypergeometric(available,extra)
        groups=np.repeat(eligible,repeats)
        out.append(np.column_stack((groups,np.full(len(groups),c,dtype=np.int64))))
    result=np.concatenate(out)
    return rng.permutation(result)


def population_sample(store,ids,cap,seed):
    """Sample distinct group/class pairs, preserve each split's exact class mass.

    Largest 20% of cap selected with certainty, uniform sample of remaining
    pairs. Calibrated design weights sum to the known class flow total. Report
    estimates separately for ambiguous/consistent groups. This is not a census
    unless all classes selected all groups, nor a population risk guarantee.
    """
    if cap<2:
        raise ValueError("Need cap >=2")
    rng=np.random.default_rng(seed);pairs=[];ws=[];counts=[];pis=[];info=[]
    for c,label in enumerate(store.classes):
        g=ids[store.hist[ids,c]>0];n=len(g);raw=store.hist[g,c];mass=int(raw.sum())
        if n<=cap:
            picked=g;pi=np.ones(n);certain=n
        else:
            certain=max(1,cap//5)
            order=np.lexsort((g,-raw));head=g[order[:certain]];tail=g[order[certain:]]
            pick=rng.choice(tail,cap-certain,replace=False)
            picked=np.concatenate((head,pick));pi=np.r_[np.ones(certain),np.full(len(pick),len(pick)/len(tail))]
        multiplicity=store.hist[picked,c];ht=multiplicity/pi
        w=ht*mass/ht.sum()
        pairs.append(np.column_stack((picked,np.full(len(picked),c,dtype=np.int64))))
        ws.extend(w);counts.extend(multiplicity);pis.extend(pi)
        info.append(dict(label=label,population_groups=n,population_rows=mass,selected_groups=len(picked),
                         certainty_groups=certain,ht_estimated_rows=float(ht.sum()),weighted_rows=float(w.sum()),
                         exact=bool(n<=cap)))
    pairs=np.concatenate(pairs)
    return pairs,np.asarray(ws),np.asarray(counts,dtype=np.int64),np.asarray(pis),info


def client_pools(train,clients,target,holders,seed,alpha=.5):
    """Whole feature groups assigned once; target-containing groups concentrate.

    Non-target groups are allocated by their sampled dominant class with
    independent RNG streams. Moving a mixed target group can also move its
    other class labels; this unavoidable co-movement is reported.
    """
    groups,inv=np.unique(train[:,0],return_inverse=True);k=int(train[:,1].max()+1)
    h=np.zeros((len(groups),k),dtype=np.int64)
    np.add.at(h,(inv,train[:,1]),1)
    strata=np.argmax(h,axis=1);strata[h[:,target]>0]=target
    designated=np.random.default_rng(seed+9001).permutation(clients)[:holders]
    owners=np.full(len(groups),-1,dtype=int)
    for c in np.unique(strata):
        rng=np.random.default_rng(seed+104729*(int(c)+1))
        vals=rng.permutation(np.flatnonzero(strata==c))
        available=designated if c==target else np.arange(clients)
        if c==target:
            if len(vals)<holders:
                raise ValueError("Insufficient target-containing groups")
            owners[vals[:holders]]=available;vals=vals[holders:]
        p=rng.dirichlet(np.full(len(available),alpha))
        owners[vals]=rng.choice(available,size=len(vals),p=p)
    pools=[np.flatnonzero(owners[inv]==i) for i in range(clients)]
    if min(map(len,pools))==0:
        raise ValueError("Empty client")
    if (owners<0).any() or len(np.unique(np.concatenate(pools)))!=len(train):
        raise ArithmeticError("Incomplete client allocation")
    return pools,designated


def matched_reference(ref,target,seed):
    target_idx=np.flatnonzero(ref[:,1]==target)
    non=np.flatnonzero(ref[:,1]!=target);rng=np.random.default_rng(seed);removable=[]
    for c in np.unique(ref[non,1]):
        group=rng.permutation(non[ref[non,1]==c])
        removable.extend(group[3:].tolist())
    if len(removable)<len(target_idx):
        raise ValueError("Matched reference budget unavailable")
    drop=rng.choice(removable,len(target_idx),replace=False)
    return ref[np.setdiff1d(np.arange(len(ref)),drop)],ref[non]


def seed_design(store,splits,seed,profile):
    from sklearn.preprocessing import StandardScaler
    train=class_pairs(store,splits["train"],profile["caps"]["train"],seed+1)
    val=class_pairs(store,splits["validation"],profile["caps"]["validation"],seed+2)
    ref=class_pairs(store,splits["reference"],profile["caps"]["reference"],seed+3,False)
    counts=store.hist[splits["train"]].sum(0);benign=store.classes.index("benign")
    eligible=sorted((i for i in range(len(store.classes)) if i!=benign),key=lambda c:(counts[c],store.classes[c]))
    rare=eligible[:min(3,len(eligible))];n=profile["clients"]
    target=next((c for c in eligible if len(np.unique(train[train[:,1]==c,0]))>=n and
                 np.sum(ref[:,1]==c)>=3),None)
    if target is None:
        raise ValueError("No eligible concentrated class")
    full,missing=matched_reference(ref,target,seed+4)
    non,nh=client_pools(train,n,target,n,seed+11)
    conc,ch=client_pools(train,n,target,2,seed+11)
    target_groups=np.unique(train[train[:,1]==target,0]);outside=~np.isin(train[:,0],target_groups)
    if any(not np.array_equal(a[outside[a]],b[outside[b]]) for a,b in zip(non,conc)):
        raise ArithmeticError("Non-target-group allocation drift")
    faults=np.random.default_rng(seed+30).permutation(n)
    two=sorted(faults[:max(1,n//5)].tolist());four=sorted(faults[:max(1,2*n//5)].tolist())
    specs=[("non_iid_clean",non,nh,full,[],"none"),
           ("concentrated_clean",conc,ch,full,[],"none"),
           ("concentrated_missing",conc,ch,missing,[],"none"),
           ("reverse_missing",conc,ch,missing,two,"reverse"),
           ("noise_40_missing",conc,ch,missing,four,"noise")]
    scaler=StandardScaler().fit(store.x[train[:,0]])
    audit=dict(seed=seed,classes=store.classes,rare_targets=rare,concentrated_target=int(target),
               selected_train=fingerprint(train),selected_validation=fingerprint(val),selected_reference=fingerprint(ref),
               scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
               train_sample_rows=np.bincount(train[:,1],minlength=len(store.classes)).tolist(),
               target_groups=len(target_groups),co_moved_non_target_rows=int(np.sum(~outside & (train[:,1]!=target))),
               reference_budget_pairs=len(full),reference_full_unique_groups=len(np.unique(full[:,0])),
               reference_missing_unique_groups=len(np.unique(missing[:,0])))
    return train,val,rare,int(target),specs,scaler,audit


def qualify(store,profile):
    splits=outer_split(store)
    for seed in profile["seeds"]:
        seed_design(store,splits,seed,profile)
    return dict(qualified=True,split_audit={k:histogram_audit(store.hist[ids],store.classes) for k,ids in splits.items()},
                split_sha256={k:fingerprint(ids) for k,ids in splits.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=EXTERNAL);a=p.parse_args()
    store,source=load_store(a.dataset)
    print(json.dumps(dict(source=source,group_audit=store.audit,qualification=qualify(store,PROFILE)),indent=2))


if __name__=="__main__":
    main()

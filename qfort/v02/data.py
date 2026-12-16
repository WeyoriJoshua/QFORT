"""Feature-equivalence group split preserving sampled row multiplicity."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from qfort.partition import FEATURES


def group_table(frame):
    x = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Nonfinite features")
    if frame["Attack"].isna().any():
        raise ValueError("Missing attack labels")
    labels = frame["Attack"].astype(str).str.strip().str.lower()
    binary = pd.to_numeric(frame["Label"], errors="raise")
    if not binary.isin([0, 1]).all() or not ((binary == 0) == (labels == "benign")).all():
        raise ValueError("Inconsistent attack/binary labels")
    grouped = x.assign(target=labels.to_numpy()).groupby(
        FEATURES + ["target"], sort=True, dropna=False).size().rename("count").reset_index()
    conflict = grouped.duplicated(FEATURES, keep=False)
    clean = grouped.loc[~conflict].reset_index(drop=True)
    audit = {"raw_rows": int(len(frame)),
             "raw_class_counts": {str(k):int(v) for k,v in labels.value_counts().items()},
             "conflicting_rows": int(grouped.loc[conflict, "count"].sum()),
             "conflicting_class_counts": {str(k):int(v) for k,v in grouped.loc[conflict].groupby("target")["count"].sum().items()},
             "consistent_rows": int(clean["count"].sum()),
             "unique_consistent_groups": int(len(clean)),
             "consistent_class_counts": {str(k):int(v) for k,v in clean.groupby("target")["count"].sum().items()},
             "unique_groups_by_class": {str(k):int(v) for k,v in clean.target.value_counts().items()}}
    if set(clean.target) != set(labels):
        raise ValueError("Cleaning eliminated a class")
    return clean, audit


def split_groups(table, seed, caps):
    """Split before sampling; four disjoint feature groups, 55/15/15/15 percent."""
    classes = sorted(table.target.unique())
    yg = pd.Categorical(table.target, categories=classes).codes.astype(np.int64)
    all_ids = np.arange(len(table))
    train, rest = train_test_split(all_ids, test_size=.45, stratify=yg, random_state=seed)
    val, rest = train_test_split(rest, test_size=2/3, stratify=yg[rest], random_state=seed+1)
    ref, test = train_test_split(rest, test_size=.5, stratify=yg[rest], random_state=seed+2)
    groups = dict(train=train, validation=val, reference=ref, test=test)
    rng = np.random.default_rng(seed+3)
    counts = table["count"].to_numpy(dtype=np.int64)
    # Keep at least one row per selected group, then sample remaining multiplicity
    # without replacement. Stratified development cap alters natural prevalence.
    selected, blocks, support = {}, {}, {}
    for name, ids in groups.items():
        chosen = []
        for c in range(len(classes)):
            candidates = ids[yg[ids] == c]
            if not len(candidates):
                raise ValueError("Class missing in group split")
            cap = caps[name]
            if len(candidates) > cap:
                candidates = rng.choice(candidates, size=cap, replace=False)
            n = counts[candidates]
            remain = min(cap-len(candidates), int((n-1).sum()))
            extra = rng.multivariate_hypergeometric(n-1, remain) if remain else np.zeros(len(n), dtype=int)
            chosen.extend(np.repeat(candidates, 1+extra).tolist())
        selected[name] = rng.permutation(np.asarray(chosen,dtype=np.int64))
        blocks[name] = table.iloc[selected[name]][FEATURES].to_numpy(dtype=np.float64)
        support[name] = {"population_rows": np.bincount(yg[ids],weights=counts[ids],minlength=len(classes)).astype(int).tolist(),
                         "population_groups":np.bincount(yg[ids],minlength=len(classes)).tolist(),
                         "sample_rows":np.bincount(yg[selected[name]],minlength=len(classes)).tolist(),
                         "sample_groups":np.bincount(yg[np.unique(selected[name])],minlength=len(classes)).tolist()}
    scaler = StandardScaler().fit(blocks["train"])
    arrays = {k:scaler.transform(v).astype(np.float32) for k,v in blocks.items()}
    ys = {k:yg[v] for k,v in selected.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite scaled features")
    for i,a in enumerate(groups):
        for b in list(groups)[i+1:]:
            if np.intersect1d(groups[a],groups[b]).size:
                raise AssertionError("Group overlap")
    # Rare targets selected only from training population counts.
    attacks = [i for i,c in enumerate(classes) if c!="benign"]
    rare = sorted(attacks,key=lambda c:(support["train"]["population_rows"][c],classes[c]))[:min(3,len(attacks))]
    audit = {"classes":classes,"features":FEATURES,"support":support,"rare_targets":rare,
             "group_split_sha256":{k:hashlib.sha256(np.sort(v).astype("<i8").tobytes()).hexdigest() for k,v in groups.items()},
             "selected_group_sequence_sha256":{k:hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for k,v in selected.items()},
             "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist()}
    return arrays,ys,selected,rare,audit


def client_pools(group_ids, y, clients, alpha, target, holders, seed):
    """Allocate feature groups once; repeated rows cannot cross clients."""
    unique, first, inverse = np.unique(group_ids,return_index=True,return_inverse=True)
    g_y = y[first]
    # Independent class RNG streams ensure concentration changes only the target
    # class allocation, with all other groups held fixed at a given alpha.
    designated = np.random.default_rng(seed+9001).permutation(clients)[:holders]
    gp = [[] for _ in range(clients)]
    for c in np.unique(g_y):
        rng = np.random.default_rng(seed+104729*(int(c)+1))
        ids = rng.permutation(np.flatnonzero(g_y==c))
        eligible = designated if c==target else np.arange(clients)
        if c==target:
            if len(ids)<holders:
                raise ValueError("Not enough distinct rare groups for requested holders")
            for k,i in zip(eligible,ids[:holders]):
                gp[k].append(i)
            ids=ids[holders:]
        p = (np.ones(len(eligible))/len(eligible) if np.isinf(alpha)
             else rng.dirichlet(np.full(len(eligible),alpha)))
        for k,i in zip(rng.choice(eligible,size=len(ids),p=p),ids):
            gp[k].append(i)
    if min(map(len,gp))==0:
        raise ValueError("Empty group client; scenario not qualified")
    pools = [np.flatnonzero(np.isin(inverse,p)) for p in gp]
    if len(np.concatenate(pools)) != len(y) or len(np.unique(np.concatenate(pools))) != len(y):
        raise AssertionError("Client allocation incomplete")
    return pools,designated


def kci(pools,y,target):
    counts = np.array([(y[p]==target).sum() for p in pools],dtype=float)
    p = counts/counts.sum()
    return float((len(p)*np.sum(p*p)-1)/(len(p)-1))

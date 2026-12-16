"""Deterministic development data split and client allocation."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Explicit numeric feature schema; exclude addresses, ports, timestamps, labels.
FEATURES = ["PROTOCOL", "L7_PROTO", "IN_BYTES", "OUT_BYTES", "IN_PKTS",
            "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
            "FLOW_DURATION_MILLISECONDS", "MIN_TTL", "MAX_TTL",
            "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN",
            "MAX_IP_PKT_LEN"]


def prepare(frame, seed, cap):
    if not set(FEATURES + ["Attack", "Label"]).issubset(frame.columns):
        raise ValueError("Unexpected dataset schema")
    x = frame[FEATURES].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    labels = frame["Attack"].astype(str).str.strip().str.lower()
    binary = pd.to_numeric(frame["Label"], errors="raise")
    if not binary.isin([0, 1]).all() or not ((binary == 0) == (labels == "benign")).all():
        raise ValueError("Inconsistent binary and attack labels")
    if x.isna().any().any():
        raise ValueError("Missing or infinite features; investigate before proceeding")
    # Group identical model input vectors; drop contradictory groups rather than leak.
    work = x.assign(target=labels.to_numpy())
    counts = work.groupby(FEATURES, dropna=False)["target"].transform("nunique")
    clean = work[counts == 1].drop_duplicates(FEATURES)
    # Development only: capped sampling without replacement, not natural prevalence.
    sample = pd.concat([g.sample(n=min(cap, len(g)), random_state=seed)
                        for _, g in clean.groupby("target", sort=True)], ignore_index=True)
    classes = sorted(sample.target.unique())
    y = pd.Categorical(sample.target, categories=classes).codes.astype(np.int64)
    x = sample[FEATURES].to_numpy(dtype=np.float64)
    indices = np.arange(len(y))
    train, rest = train_test_split(indices, test_size=.4, stratify=y, random_state=seed)
    ref, test = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed)
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite processed features")
    assert not set(train) & set(ref) and not set(train) & set(test) and not set(ref) & set(test)
    audit = {"input_rows":len(frame), "conflicting_rows":int((counts != 1).sum()),
             "unique_clean_rows":len(clean), "sample_rows":len(sample),
             "split_sha256":hashlib.sha256(np.concatenate([train,ref,test]).tobytes()).hexdigest(),
             "classes":classes, "features":FEATURES,
             "scaler_mean":scaler.mean_.tolist(), "scaler_scale":scaler.scale_.tolist()}
    return z, y, train, ref, test, classes, audit


def partition(train, y, clients, alpha, rare, holders, seed):
    if not 1 <= holders <= clients or alpha <= 0:
        raise ValueError("Invalid partition parameters")
    rng = np.random.default_rng(seed)
    designated = rng.choice(clients, size=holders, replace=False)
    for _ in range(200):
        pools = [[] for _ in range(clients)]
        for c in np.unique(y[train]):
            ids = rng.permutation(train[y[train] == c])
            eligible = designated if c == rare else np.arange(clients)
            if c == rare and len(ids) < holders:
                raise ValueError("Not enough rare-class samples")
            # Guarantee one rare example per designated holder.
            if c == rare:
                for k, i in zip(eligible, ids[:holders]):
                    pools[k].append(i)
                ids = ids[holders:]
            probs = (np.ones(len(eligible)) / len(eligible) if np.isinf(alpha)
                     else rng.dirichlet(np.full(len(eligible), alpha)))
            assignments = rng.choice(eligible, size=len(ids), p=probs)
            for k, i in zip(assignments, ids):
                pools[k].append(i)
        if min(map(len, pools)) >= 8:
            result = [rng.permutation(p).astype(np.int64) for p in pools]
            assert np.array_equal(np.sort(np.concatenate(result)), np.sort(train))
            return result, designated
    raise ValueError("Unable to produce nonempty clients under this condition")


def concentration(pools, y, rare):
    n = np.array([(y[p] == rare).sum() for p in pools], dtype=float)
    p = n / n.sum()
    k = len(pools)
    return float((k * np.sum(p*p) - 1)/(k-1))

"""Validate original CICIoT2023 shards and construct a sealed group sample.

No CSV merging, raw copying or public release of feature-derived arrays.
"""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

from qfort.v02.io import digest, read_json, seal, verify, write_json
from qfort.v05.data import Store, histogram_audit
from .protocol import (SOURCE, DOWNLOAD, PAPER, LABEL_MAP, FAMILY_COUNTS,
                       VIEWS, HASH_MOD, HASH_KEY)


def source_files(root):
    root = Path(root).resolve()
    paths = sorted(root.rglob("*.csv"))
    if len(paths) != 169 or any(not p.name.startswith("part-") for p in paths):
        raise ValueError("Expected the 169 original part-*.csv shards in the extracted CSV directory")
    if len(set(p.name for p in paths)) != len(paths):
        raise ValueError("Duplicate shard names")
    return paths


def fingerprint_source(paths):
    from hashlib import sha256
    import json
    files = []
    for p in paths:
        print(f"Hashing {p.name}", flush=True)
        files.append(dict(name=p.name, bytes=p.stat().st_size, sha256=digest(p)))
    return dict(dataset="ciciot2023", publisher=SOURCE, download=DOWNLOAD,
                paper=PAPER, files=files,
                source_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                integrity="Observed SHA-256 per original shard; no publisher checksum asserted")


def read_chunks(path, features, chunksize=100000):
    header = pd.read_csv(path, nrows=0).columns
    names = {str(c).strip(): c for c in header}
    if len(names) != len(header) or not set((*features, "label")).issubset(names):
        raise ValueError(f"Unexpected original CSV columns: {path.name}")
    with pd.read_csv(path, usecols=[names[c] for c in (*features, "label")],
                             dtype={names[c]: "float64" for c in features},
                             chunksize=chunksize) as reader:
        for chunk in reader:
            chunk.columns = [str(c).strip() for c in chunk.columns]
            labels = chunk.label.astype("string").str.strip()
            if labels.isna().any() or not labels.isin(LABEL_MAP).all():
                raise ValueError(f"Unknown or missing native labels: {path.name}")
            x = chunk[list(features)].to_numpy(dtype="<f4", copy=True)
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite features in {path.name}")
            x[x == 0] = 0.
            yield x, labels


def bucket_mask(x):
    # hash entire float32 feature vector, independent of label, row and shard.
    # Fixed implementation and pandas version in manifest. Blobs delimit groups.
    h = pd.util.hash_pandas_object(pd.DataFrame(x), index=False,
                                 hash_key=HASH_KEY).to_numpy(dtype=np.uint64)
    return h % HASH_MOD == 0


def build_cache(paths, source, view, target):
    target = Path(target)
    features = VIEWS[view]
    classes = sorted(FAMILY_COUNTS)
    cmap = {c: i for i, c in enumerate(classes)}
    observed = Counter()
    selected = Counter()
    with tempfile.TemporaryDirectory(prefix="qfort07_", dir=target.parent) as tmp:
        tmp = Path(tmp)
        result = tmp/"sealed"; result.mkdir()
        with closing(sqlite3.connect(tmp/"groups.sqlite")) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE g (x BLOB NOT NULL,c INT NOT NULL,n INT NOT NULL,PRIMARY KEY(x,c)) WITHOUT ROWID")
            for path, identity in zip(paths, source["files"]):
                for x, labels in read_chunks(path, features):
                    observed.update(labels.tolist())
                    keep = bucket_mask(x)
                    if not keep.any():
                        continue
                    labels = labels[keep].map(LABEL_MAP)
                    selected.update(labels.tolist())
                    rows = pd.DataFrame(x[keep], columns=list(features))
                    rows["c"] = labels.map(cmap).to_numpy()
                    grouped = rows.groupby([*features,"c"],sort=False).size().reset_index(name="n")
                    a = grouped[list(features)].to_numpy(dtype="<f4")
                    con.executemany("INSERT INTO g VALUES (?,?,?) ON CONFLICT(x,c) DO UPDATE SET n=n+excluded.n",
                                    ((v.tobytes(), int(c), int(n)) for v,c,n in zip(a,grouped.c,grouped.n)))
                    con.commit()
                if digest(path) != identity["sha256"]:
                    raise ValueError("CSV changed during ingestion")
                print(f"{view}: ingested {path.name}, {sum(observed.values()):,} source rows", flush=True)
            totals = Counter()
            for label, count in observed.items():
                totals[LABEL_MAP[label]] += count
            if set(observed) != set(LABEL_MAP) or dict(totals) != FAMILY_COUNTS:
                raise ValueError(f"Official Table 3 family counts mismatch: {dict(totals)}")
            groups = con.execute("SELECT COUNT(*) FROM (SELECT x FROM g GROUP BY x)").fetchone()[0]
            x = np.lib.format.open_memmap(result/"features.npy", mode="w+", dtype="<f4",
                                          shape=(groups,len(features)))
            hist = np.lib.format.open_memmap(result/"histograms.npy", mode="w+", dtype="<i8",
                                             shape=(groups,len(classes)))
            prev = None
            counts = np.zeros(len(classes), dtype=np.int64)
            i = 0
            for key, c, n in con.execute("SELECT x,c,n FROM g ORDER BY x,c"):
                if prev is not None and key != prev:
                    x[i] = np.frombuffer(prev, dtype="<f4"); hist[i] = counts
                    i += 1; counts.fill(0)
                prev = key; counts[c] = n
            if prev is not None:
                x[i] = np.frombuffer(prev, dtype="<f4"); hist[i] = counts; i += 1
            audit = histogram_audit(hist, classes)
            if i != groups or audit["class_rows"] != dict(selected):
                raise ArithmeticError("Selected group counts mismatch")
            x.flush(); hist.flush(); del x, hist
        audit.update(source_sha256=source["source_sha256"], source_rows=sum(observed.values()),
                     source_native_counts=dict(observed), source_family_counts=dict(totals),
                     features=list(features), view=view, hash_mod=HASH_MOD,
                     group_definition="exact raw float32 selected-feature equality",
                     estimand="finite hash-bucket group subset, not full source population")
        write_json(result/"audit.json", audit)
        seal(result)
        result.rename(target)


def load_store(paths, source, view, cache):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    target = cache/f"ciciot2023_{view}_{source['source_sha256']}"
    if not target.exists():
        build_cache(paths, source, view, target)
    verify(target)
    audit = read_json(target/"audit.json")
    if (audit["source_sha256"] != source["source_sha256"] or
        audit["features"] != list(VIEWS[view]) or audit["hash_mod"] != HASH_MOD):
        raise ValueError("Cache identity mismatch")
    return Store(np.load(target/"features.npy", mmap_mode="r", allow_pickle=False),
                 np.load(target/"histograms.npy", mmap_mode="r", allow_pickle=False),
                 sorted(FAMILY_COUNTS), audit)

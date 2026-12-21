"""Validate original CICIoT2023 shards and construct a sealed group sample.

No CSV merging, raw copying or public release of feature-derived arrays.
"""
import argparse
import csv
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
                       VIEWS, CLASS_VIEWS, CLASS_NATIVE_FEATURES, HASH_MOD, HASH_KEY)


PART_COUNT = 169
CLASS_FILE_COUNT = 309
PART_LAYOUT = "row_labeled_part_csv"
CLASS_LAYOUT = "class_directory_pcap_csv"


def layout_views(layout):
    if layout == PART_LAYOUT:
        return VIEWS
    if layout == CLASS_LAYOUT:
        return CLASS_VIEWS
    raise ValueError(f"Unknown source layout: {layout}")


def schema_id(layout):
    if layout == PART_LAYOUT:
        return "table3_part46_excluding_iat"
    if layout == CLASS_LAYOUT:
        return "class_directory39_excluding_iat"
    raise ValueError(f"Unknown source layout: {layout}")


def canonical_native(value):
    return next((label for label in LABEL_MAP if label.casefold() == value.strip().casefold()), None)


def directory_label(path):
    """Only recognized original class-directory names provide labels."""
    folder = path.parent.name
    label = "BenignTraffic" if folder.casefold() == "benign_final" else canonical_native(folder)
    if label is None:
        raise ValueError(f"Unexpected class directory: {folder}")
    return label


def identify_layout(paths):
    if paths and all(p.name.casefold().startswith("part-") for p in paths):
        return PART_LAYOUT
    if paths and all(p.name.casefold().endswith(".pcap.csv") for p in paths):
        return CLASS_LAYOUT
    raise ValueError("Mixed or unrecognized CSV packaging: use a single original CICIoT2023 CSV root")


def source_files(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("CSV root is not a directory")
    paths = sorted(root.rglob("*.csv"), key=lambda p:p.relative_to(root).as_posix().casefold())
    layout = identify_layout(paths)
    if layout == PART_LAYOUT:
        if len(paths) != PART_COUNT:
            raise ValueError(f"Expected {PART_COUNT} original part shards; found {len(paths)}")
        keys = [p.name.casefold() for p in paths]
    else:
        if len(paths) != CLASS_FILE_COUNT:
            raise ValueError(f"Expected {CLASS_FILE_COUNT} class-organized .pcap.csv files; found {len(paths)}")
        labels = [directory_label(p) for p in paths]
        if set(labels) != set(LABEL_MAP):
            raise ValueError(f"Missing native class directories: {sorted(set(LABEL_MAP)-set(labels))}")
        # Reject duplicate copies under nested roots, even when directory caps differ.
        if len({p.parent.resolve() for p in paths}) != len(LABEL_MAP):
            raise ValueError("Expected one directory for each original native class")
        keys = [f"{label}/{p.name.casefold()}" for p,label in zip(paths,labels)]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate original shard identities")
    return paths


def fingerprint_source(paths):
    from hashlib import sha256
    import json
    layout = identify_layout(paths)
    files = []
    for p in paths:
        label = directory_label(p) if layout == CLASS_LAYOUT else None
        name = f"{p.parent.name}/{p.name}" if layout == CLASS_LAYOUT else p.name
        print(f"Hashing {name}", flush=True)
        files.append(dict(name=name, native_label=label, bytes=p.stat().st_size, sha256=digest(p)))
    return dict(dataset="ciciot2023", publisher=SOURCE, download=DOWNLOAD,
                paper=PAPER, layout=layout, schema_id=schema_id(layout), files=files,
                feature_schemas={k:list(v) for k,v in layout_views(layout).items()},
                source_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                integrity="Observed SHA-256 per original shard and label identity; no publisher checksum asserted")


def header_key(value):
    key = str(value).strip().casefold()
    # Known spelling variation of the same documented magnitude feature.
    return "magnitue" if key == "magnitude" else key


def checked_header(path, features, native_label=None):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    names = {header_key(c): c for c in header}
    missing = [c for c in features if header_key(c) not in names]
    if len(names) != len(header) or missing or (native_label is None and "label" not in names):
        raise ValueError(f"Unexpected original CSV columns: {path.name}; missing={missing}; label column={'label' in names}")
    return names


def validate_headers(paths, layout):
    for p in paths:
        label = directory_label(p) if layout == CLASS_LAYOUT else None
        names = checked_header(p, layout_views(layout)["rich"], label)
        if layout == CLASS_LAYOUT:
            expected = {header_key(k) for k in CLASS_NATIVE_FEATURES}
            if set(names)-{"label"} != expected:
                raise ValueError(f"Expected the exact 39-feature class-directory export: {p.name}; "
                                 f"missing={sorted(expected-set(names))}; extra={sorted(set(names)-expected-{'label'})}")


def physical_csv_rows(path):
    """Fast preliminary count for flat numeric CSVs; parser later reconciles it."""
    lines = 0
    last = b""
    with path.open("rb") as fp:
        for block in iter(lambda:fp.read(4*1024*1024), b""):
            lines += block.count(b"\n")
            last = block[-1:]
    if last and last != b"\n":
        lines += 1
    if lines < 1:
        raise ValueError(f"Empty CSV: {path.name}")
    return lines-1


def class_layout_counts(paths):
    native = Counter()
    for p in paths:
        native[directory_label(p)] += physical_csv_rows(p)
    families = Counter()
    for label, count in native.items():
        families[LABEL_MAP[label]] += count
    return dict(native= dict(sorted(native.items())), families=dict(sorted(families.items())),
                total=sum(native.values()), counting="physical records excluding headers; numeric flat CSV")


def require_published_counts(counts):
    # Do not treat a different export as the reported Table 3 population.
    if set(counts["native"]) != set(LABEL_MAP) or any(n <= 0 for n in counts["native"].values()) or counts["families"] != FAMILY_COUNTS:
        raise ValueError("Observed release differs from Table 3 counts. Stop before training; "
                         "share the printed count audit for a prospective source-specific decision.")


def read_chunks(path, features, chunksize=100000, native_label=None):
    names = checked_header(path, features, native_label)
    if native_label is not None and native_label not in LABEL_MAP:
        raise ValueError(f"Unknown directory label: {native_label}")
    actual = [names[header_key(c)] for c in features]
    label_column = names.get("label")
    columns = actual + ([label_column] if label_column is not None else [])
    normalized = {v:k for k,v in zip(features, actual)}
    with pd.read_csv(path, usecols=columns,
                     dtype={c:"float64" for c in actual}, chunksize=chunksize) as reader:
        for chunk in reader:
            if label_column is None:
                labels = pd.Series(native_label, index=chunk.index, dtype="string")
            else:
                lookup = {label.casefold():label for label in LABEL_MAP}
                labels = chunk[label_column].astype("string").str.strip().str.casefold().map(lookup)
                if labels.isna().any():
                    raise ValueError(f"Unknown or missing native labels: {path.name}")
                if native_label is not None and not (labels == native_label).all():
                    raise ValueError(f"CSV label disagrees with class directory: {path.name}")
            x = chunk.rename(columns=normalized)[list(features)].to_numpy(dtype="<f4", copy=True)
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
    features = layout_views(source["layout"])[view]
    classes = sorted(FAMILY_COUNTS)
    cmap = {c: i for i, c in enumerate(classes)}
    observed = Counter()
    selected = Counter()
    file_rows = {}
    with tempfile.TemporaryDirectory(prefix="qfort07_", dir=target.parent) as tmp:
        tmp = Path(tmp)
        result = tmp/"sealed"; result.mkdir()
        with closing(sqlite3.connect(tmp/"groups.sqlite")) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE g (x BLOB NOT NULL,c INT NOT NULL,n INT NOT NULL,PRIMARY KEY(x,c)) WITHOUT ROWID")
            for path, identity in zip(paths, source["files"]):
                rows_read = 0
                for x, labels in read_chunks(path, features, native_label=identity["native_label"]):
                    observed.update(labels.tolist())
                    rows_read += len(labels)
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
                file_rows[identity["name"]] = rows_read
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
        audit.update(source_sha256=source["source_sha256"], source_layout=source["layout"],
                     source_rows=sum(observed.values()), source_file_rows=file_rows,
                     source_schema_id=source["schema_id"],
                     source_native_counts=dict(observed), source_family_counts=dict(totals),
                     features=list(features), view=view, hash_mod=HASH_MOD,
                     group_definition="exact raw float32 selected-feature equality",
                     estimand="finite hash-bucket group subset, not full source population")
        write_json(result/"audit.json", audit)
        seal(result)
        result.rename(target)


def verify_source_accounting(audit, source):
    """Reconcile manifest file identities, native/family totals and row counts."""
    native = audit["source_native_counts"]
    totals = Counter()
    if set(native) != set(LABEL_MAP) or any(type(n) is not int or n <= 0 for n in native.values()):
        raise ValueError("Invalid native source counts")
    for label, count in native.items():
        totals[LABEL_MAP[label]] += count
    file_rows = audit["source_file_rows"]
    files = source["files"]
    if (len(files) != (CLASS_FILE_COUNT if source["layout"] == CLASS_LAYOUT else PART_COUNT)
        or source["layout"] not in (CLASS_LAYOUT, PART_LAYOUT)
        or len({f["name"] for f in files}) != len(files)
        or set(file_rows) != {f["name"] for f in files}
        or any(type(n) is not int or n < 0 for n in file_rows.values())
        or sum(file_rows.values()) != sum(native.values())
        or audit["source_rows"] != sum(native.values())
        or audit["source_layout"] != source["layout"]
        or audit["source_sha256"] != source["source_sha256"]
        or audit.get("source_schema_id") != source.get("schema_id")
        or dict(totals) != FAMILY_COUNTS or audit["source_family_counts"] != FAMILY_COUNTS):
        raise ValueError("Source packaging/accounting mismatch")
    if source["layout"] == CLASS_LAYOUT:
        check = Counter()
        for f in files:
            if f["native_label"] not in LABEL_MAP:
                raise ValueError("Unknown class-folder manifest label")
            check[f["native_label"]] += file_rows[f["name"]]
        if dict(check) != native:
            raise ValueError("Per-file and native-label counts disagree")

def load_store(paths, source, view, cache):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    target = cache/f"ciciot2023_{view}_{source['source_sha256']}"
    if not target.exists():
        build_cache(paths, source, view, target)
    verify(target)
    audit = read_json(target/"audit.json")
    if (audit["source_sha256"] != source["source_sha256"] or
        audit["features"] != list(layout_views(source["layout"])[view]) or audit["hash_mod"] != HASH_MOD or
        audit.get("source_layout") != source["layout"]):
        raise ValueError("Cache identity mismatch")
    verify_source_accounting(audit,source)
    return Store(np.load(target/"features.npy", mmap_mode="r", allow_pickle=False),
                 np.load(target/"histograms.npy", mmap_mode="r", allow_pickle=False),
                 sorted(FAMILY_COUNTS), audit)


def main():
    parser = argparse.ArgumentParser(description="Inspect original CICIoT2023 packaging and headers")
    parser.add_argument("--inspect", required=True, type=Path)
    args = parser.parse_args()
    files = source_files(args.inspect)
    layout = identify_layout(files)
    validate_headers(files, layout)
    views = layout_views(layout)
    print(f"Packaging PASS: {layout}; {len(files)} CSVs; "
          f"rich={len(views['rich'])}, compact={len(views['compact'])} features.", flush=True)
    if layout == CLASS_LAYOUT:
        import json
        print("Counting source records before expensive preprocessing...", flush=True)
        counts = class_layout_counts(files)
        print("Data-only count audit:", json.dumps(counts, sort_keys=True), flush=True)
        require_published_counts(counts)
        print("Preliminary Table 3 family counts PASS.", flush=True)
    print("Full source-family counts and hashes will be validated during ingestion before training.", flush=True)


if __name__ == "__main__":
    main()

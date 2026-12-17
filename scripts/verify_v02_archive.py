"""Verify a completed Q-FORT v0.2 development ZIP without extracting raw data.

Usage: python scripts/verify_v02_archive.py artifacts/QFORT_v02_*.zip
Use a single explicit ZIP path on Windows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

MODELS = {
    "mlp": ("fedavg", "fedprox", "median", "trimmed", "reference", "easa"),
    "periodic": ("fedavg", "fedprox", "median", "trimmed", "reference",
                 "circular", "easa", "easa_euclidean"),
    "quantum": ("fedavg", "fedprox", "median", "trimmed", "reference",
                "circular", "easa", "easa_euclidean"),
    "quantum_noent": ("fedavg", "easa"),
}
SCENARIOS = ("iid_clean", "non_iid_clean", "concentrated_clean",
             "concentrated_missing", "stale_full", "stale_missing",
             "reverse_full", "reverse_missing")
SCALARS = ("macro_f1", "mcc", "rare_recall", "balanced_accuracy", "nll",
           "brier", "validation_macro_f1", "validation_rare_recall",
           "seconds", "parameters", "concentration", "reference_groups",
           "selected_round")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)


def verify(path: Path) -> dict:
    with ZipFile(path) as archive:
        require(archive.testzip() is None, "Archive CRC check failed")
        members = {}
        roots = set()
        for info in archive.infolist():
            if info.is_dir():
                continue
            p = PurePosixPath(info.filename.replace("\\", "/"))
            require(not p.is_absolute() and len(p.parts) >= 2
                    and ".." not in p.parts, "Invalid archive member path")
            roots.add(p.parts[0])
            key = "/".join(p.parts[1:])
            require(key not in members, f"Duplicate archive member: {key}")
            members[key] = info
        require(len(roots) == 1, "Expected one archive root")

        def read(name: str) -> bytes:
            return archive.read(members[name])

        def load(name: str):
            return json.loads(read(name))

        hashes = load("sha256.json")
        require(set(hashes) == set(members) - {"sha256.json"},
                "Hash manifest does not cover all files")
        for name, expected in hashes.items():
            require(hashlib.sha256(read(name)).hexdigest() == expected,
                    f"SHA-256 mismatch: {name}")

        manifest = load("manifest.json")
        require(manifest["version"] == "0.2.0"
                and manifest["profile"] == "development"
                and manifest["publication_eligible"] is False,
                "Expected v0.2 development manifest")
        cfg = manifest["configuration"]
        seeds = cfg["seeds"]
        rounds = cfg["rounds"]
        require(seeds == [17, 29, 43] and rounds == 25
                and cfg["clients"] == 10, "Unexpected development configuration")

        expected_keys = {(s, c, m, a) for s in seeds for c in SCENARIOS
                         for m, methods in MODELS.items() for a in methods}
        rows = list(csv.DictReader(io.StringIO(read("metrics.csv").decode())))
        keys = [(int(r["seed"]), r["scenario"], r["model"], r["method"])
                for r in rows]
        require(len(keys) == len(set(keys)) and set(keys) == expected_keys,
                "Missing, duplicate or unexpected experiment keys")

        rare = {}
        for seed in seeds:
            audit = load(f"seed_{seed}/audit.json")
            rare[seed] = audit["rare_targets"]
            with np.load(io.BytesIO(read(f"seed_{seed}/groups.npz")),
                         allow_pickle=False) as data:
                require(set(data.files) == {"train", "validation",
                                             "reference", "test"},
                        f"Invalid split names: {seed}")
                splits = {k: data[k] for k in data.files}
                for k, values in splits.items():
                    fingerprint = hashlib.sha256(
                        values.astype("<i8").tobytes()).hexdigest()
                    require(fingerprint == audit["selected_group_sequence_sha256"][k],
                            f"Selected membership mismatch: {seed}/{k}")
                for a, b in itertools.combinations(splits, 2):
                    require(not np.intersect1d(splits[a], splits[b]).size,
                            f"Selected feature-group leakage: {seed}/{a}/{b}")

        fallback = 0
        easa_rounds = 0
        worms_nonzero = 0
        for key, row in zip(keys, rows):
            seed, scenario, model, method = key
            name = f"seed_{seed}/{scenario}/{model}_{method}.json"
            block = load(name)
            r, t = block["result"], block["trajectory"]
            require((r["seed"], r["scenario"], r["model"], r["method"]) == key,
                    f"Result key mismatch: {name}")
            require([x["round"] for x in t] == list(range(1, rounds + 1)),
                    f"Trajectory incomplete: {name}")
            best = max(t, key=lambda x: x["validation_macro_f1"])
            require(best["round"] == r["selected_round"]
                    and close(best["validation_macro_f1"], r["validation_macro_f1"])
                    and close(best["validation_rare_recall"], r["validation_rare_recall"]),
                    f"Validation selection mismatch: {name}")
            for field in SCALARS:
                require(close(row[field], r[field]),
                        f"CSV/JSON mismatch: {name}/{field}")
            matrix = np.asarray(r["confusion"], dtype=np.int64)
            require(matrix.shape == (10, 10) and (matrix >= 0).all(),
                    f"Invalid confusion matrix: {name}")
            support, predicted = matrix.sum(1), matrix.sum(0)
            require((support > 0).all(), f"Missing test class: {name}")
            tp = np.diag(matrix)
            recall = tp / support
            macro_f1 = np.mean(2 * tp / (support + predicted))
            n = float(matrix.sum())
            denominator = math.sqrt((n*n - float(predicted @ predicted)) *
                                    (n*n - float(support @ support)))
            mcc = (n*tp.sum() - support @ predicted) / denominator if denominator else 0
            require(np.array_equal(support, r["class_support"])
                    and np.allclose(recall, r["per_class_recall"], rtol=1e-10)
                    and close(macro_f1, r["macro_f1"])
                    and close(mcc, r["mcc"])
                    and close(recall.mean(), r["balanced_accuracy"])
                    and close(recall[rare[seed]].mean(), r["rare_recall"]),
                    f"Confusion-derived metric mismatch: {name}")
            worms_nonzero += bool(recall[9] > 0)
            if method == "easa":
                easa_rounds += len(t)
                fallback += sum(x["fallback"] for x in t)

        with path.open("rb") as source:
            sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        return {
            "status": "PASS",
            "archive": path.name,
            "sha256": sha256,
            "commit": manifest["commit"],
            "files": len(members),
            "checksums_verified": len(hashes),
            "experiments": len(keys),
            "rounds": len(keys) * rounds,
            "selected_split_overlap": False,
            "easa_rounds": easa_rounds,
            "easa_fallback_rounds": fallback,
            "worms_nonzero_runs": worms_nonzero,
            "publication_eligible": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2))


if __name__ == "__main__":
    main()

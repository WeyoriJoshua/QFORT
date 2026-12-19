"""Reproduce the retrospective v0.5 external-campaign audit from local ZIPs.

Run from the repository root with the pinned v0.5 dependencies installed.
Never publish the input ZIPs or their per-group membership/prediction arrays.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from qfort.v05.audit import audit_run

ENDPOINTS = [
    "population_macro_f1", "population_rare_recall", "population_mcc",
    "population_partial_auc", "fpr01_test_tpr", "fpr01_test_fpr",
    "fpr01_test_rare_recall", "fpr05_test_tpr", "fpr05_test_fpr",
    "fpr05_test_rare_recall", "group_macro_f1", "ambiguous_accuracy",
    "consistent_accuracy",
]
CONTROLS = ["fedavg", "median", "reference", "qfort"]
EXPECTED = {"nf_cic_v2", "nf_ton_v2"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_archive(path, target):
    # Reject duplicate or escaping member paths before extracting.
    with zipfile.ZipFile(path) as archive:
        seen = set()
        for member in archive.infolist():
            destination = (target / member.filename.replace("\\", "/")).resolve()
            if not destination.is_relative_to(target.resolve()) or destination in seen:
                raise ValueError(f"Unsafe archive member: {member.filename}")
            seen.add(destination)
            if member.is_dir() or member.filename.endswith("\\"):
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
    manifests = list(target.rglob("manifest.json"))
    if len(manifests) != 1:
        raise ValueError("Expected exactly one run manifest")
    return manifests[0].parent


def summarize(frame):
    return frame.groupby(["dataset", "method"])[ENDPOINTS].mean().reset_index()


def paired(frame):
    """Matched deltas; seed counts are descriptive, not significance tests."""
    records = []
    for dataset, d in frame.groupby("dataset"):
        scopes = [("all", "all", d)]
        scopes += [("model", name, g) for name, g in d.groupby("model")]
        scopes += [("scenario", name, g) for name, g in d.groupby("scenario")]
        scopes += [("model_scenario", f"{m}/{s}", g)
                   for (m, s), g in d.groupby(["model", "scenario"])]
        for scope, name, group in scopes:
            wide = group.pivot(index=["seed", "model", "scenario"],
                               columns="method", values=ENDPOINTS)
            for control in CONTROLS:
                for endpoint in ENDPOINTS:
                    delta = wide[endpoint]["qfort_adaptive"] - wide[endpoint][control]
                    seeds = delta.groupby("seed").mean()
                    records.append(dict(dataset=dataset, scope=scope, cell=name,
                                        control=control, endpoint=endpoint,
                                        n_pairs=len(delta), mean_delta=delta.mean(),
                                        positive_pairs=int((delta > 1e-10).sum()),
                                        negative_pairs=int((delta < -1e-10).sum()),
                                        positive_seed_means=int((seeds > 1e-10).sum()),
                                        negative_seed_means=int((seeds < -1e-10).sum()),
                                        seed_mean_min=seeds.min(), seed_mean_max=seeds.max()))
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", nargs=2, type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    frames, checks, partitions = [], {}, []
    with tempfile.TemporaryDirectory(prefix="qfort_v05_") as tmp:
        for i, path in enumerate(args.archives):
            root = extract_archive(path, Path(tmp) / str(i))
            manifest = read_json(root / "manifest.json")
            data = read_json(root / "data_audit.json")
            # Archive names are not used as scientific dataset identifiers.
            ds = manifest["source"]["dataset"]
            if ds not in EXPECTED or ds in checks:
                raise ValueError(f"Unexpected or repeated dataset: {ds}")
            audit = audit_run(root)
            if audit["runs"] != 500 or audit["rounds"] != 12500:
                raise ValueError("Incomplete external matrix")
            with path.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
            checks[ds] = dict(archive=path.name, archive_sha256=sha,
                              training_commit=manifest["commit"], audit=audit,
                              data=data)
            f = pd.read_csv(root / "metrics.csv").assign(dataset=ds)
            if (f.fpr01_calibration_fpr.gt(.01 + 1e-10).any()
                    or f.fpr05_calibration_fpr.gt(.05 + 1e-10).any()):
                raise ValueError("Calibration threshold exceeded its target")
            frames.append(f)
            for role, values in read_json(root / "holdout_audit.json")["splits"].items():
                total = sum(values["class_rows"].values())
                partitions.append(dict(dataset=ds, role=role, rows=total,
                                       benign_fraction=values["class_rows"]["benign"] / total))
    frame = pd.concat(frames, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "integrity.json").write_text(json.dumps(checks, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    summarize(frame).to_csv(args.out / "method_means.csv", index=False)
    frame.groupby(["dataset", "scenario", "model", "method"])[ENDPOINTS].mean().to_csv(
        args.out / "cell_means.csv")
    paired(frame).to_csv(args.out / "paired_contrasts.csv", index=False)
    cal = frame.assign(exceed01=frame.fpr01_test_fpr > .01 + 1e-10,
                       exceed05=frame.fpr05_test_fpr > .05 + 1e-10,
                       zero_rare01=frame.fpr01_test_rare_recall <= 1e-10)
    cal.groupby(["dataset", "method"]).agg(
        runs=("seed", "size"), exceed01=("exceed01", "sum"),
        exceed05=("exceed05", "sum"), zero_rare01=("zero_rare01", "sum"),
        mean_fpr01=("fpr01_test_fpr", "mean"), mean_tpr01=("fpr01_test_tpr", "mean"),
        mean_fpr05=("fpr05_test_fpr", "mean"), mean_tpr05=("fpr05_test_tpr", "mean"),
        max_fpr01=("fpr01_test_fpr", "max"), max_fpr05=("fpr05_test_fpr", "max")
    ).to_csv(args.out / "calibration.csv")
    pd.DataFrame(partitions).to_csv(args.out / "partitions.csv", index=False)
    frame.groupby(["dataset", "model"])[["parameters", "seconds", "communication_payload_bytes"]].mean().to_csv(
        args.out / "architecture_cost.csv")
    frame.groupby(["dataset", "method"])[["fallback_rate", "zero_step_rate",
        "mean_reference_coverage", "mean_reference_reliability", "mean_blend",
        "mean_support_suppression", "mean_fault_weight", "mean_fault_direct_norm",
        "mean_clipped_fraction", "mean_effective_clients"]].mean().to_csv(
        args.out / "diagnostic_means.csv")
    print("PASS: archived results audited and descriptive comparison tables written")


if __name__ == "__main__":
    main()

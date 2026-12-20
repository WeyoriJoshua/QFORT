"""Comparison protocol fixed before independent Q-FORT retraining.

Compares two *sealed* full run directories, never reuses archived predictions
to train, and emits aggregate-only information. A comparison pass alone
does not establish that a candidate was independently trained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ("seed", "scenario", "model", "method")
SEEDS = (101, 103, 107, 109, 113)
MODELS = ("mlp", "periodic", "quantum", "quantum_noent")
SCENARIOS = ("non_iid_clean", "concentrated_clean", "concentrated_missing", "reverse_missing", "noise_40_missing")
METHODS = ("fedavg", "median", "reference", "qfort", "qfort_adaptive")
EXTRA = ("trimmed_40", "geomedian", "circular_fedavg", "qfort_anchor")
MANIFEST_FIELDS = ("commit", "version", "profile", "configuration", "holdout_seed",
                   "aggregation", "max_blend", "radius_rule", "selection_rule",
                   "fpr_targets", "expected_runs", "device", "publication_eligible")
CORE_ENV = ("python", "numpy", "pandas", "sklearn", "torch", "pennylane")
PRIMARY = ("population_macro_f1", "population_mcc", "population_rare_recall",
           "fpr01_test_fpr", "fpr01_test_tpr", "fpr01_test_rare_recall",
           "fpr05_test_fpr", "fpr05_test_tpr", "fpr05_test_rare_recall")
TOLERANCES = {
    "metric": {"atol": 1e-8, "rtol": 1e-10},
    "mass": {"atol": 1e-5, "rtol": 1e-10},
    "score_or_trajectory": {"atol": 1e-5, "rtol": 1e-6},
    "population_weights": {"atol": 1e-8, "rtol": 1e-10},
    "scaler": {"atol": 1e-8, "rtol": 1e-10},
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_seal(root):
    expected = load(root / "sha256.json")
    actual = {p.relative_to(root).as_posix(): sha256(p)
              for p in root.rglob("*") if p.is_file() and p != root / "sha256.json"}
    if expected != actual:
        raise ValueError(f"Inventory mismatch: {root}")
    return len(actual)


def rows(root):
    with (root / "metrics.csv").open(encoding="utf-8", newline="") as f:
        values = list(csv.DictReader(f))
    out = {}
    for row in values:
        key = (int(row["seed"]), row["scenario"], row["model"], row["method"])
        if key in out:
            raise ValueError(f"Duplicate experiment key: {key}")
        out[key] = row
    return out


def expected_keys(version):
    if version not in ("0.5.0", "0.6.0"):
        raise ValueError(f"Unsupported version {version}")
    methods = METHODS + EXTRA if version == "0.6.0" else METHODS
    return {(seed, s, m, a) for seed in SEEDS for s in SCENARIOS
            for m in MODELS for a in methods}


def gate(row):
    return (float(row["fpr01_test_fpr"]) <= .01 + 1e-12
            and float(row["fpr01_test_tpr"]) >= .8
            and float(row["fpr01_test_rare_recall"]) >= .5)


class Comparison:
    def __init__(self):
        self.counts = defaultdict(int)
        self.failures = defaultdict(int)
        self.max_delta = defaultdict(float)
        self.examples = []

    def record(self, section, path, ok, count=1, delta=None, failed=None):
        self.counts[section] += int(count)
        if delta is not None and math.isfinite(delta):
            self.max_delta[section] = max(self.max_delta[section], float(delta))
        if not ok:
            self.failures[section] += int(count if failed is None else failed)
            # Keep aggregate identifiers and field path only, never per-record values.
            if len(self.examples) < 1000:
                self.examples.append({"section": section, "field": path,
                                      "max_abs_delta": delta if delta is None or math.isfinite(delta) else None})

    def compare(self, a, b, section, path, tol="metric"):
        if isinstance(a, dict) and isinstance(b, dict):
            self.record(section, path + ".keys", set(a) == set(b))
            for k in sorted(set(a) & set(b)):
                self.compare(a[k], b[k], section, path + "." + k, tol)
        elif isinstance(a, list) and isinstance(b, list):
            self.record(section, path + ".length", len(a) == len(b))
            for i, (x, y) in enumerate(zip(a, b)):
                self.compare(x, y, section, f"{path}[{i}]", tol)
        elif type(a) in (int, float) and type(b) in (int, float):
            if type(a) is int and type(b) is int:
                self.record(section, path, a == b, delta=abs(a-b))
            else:
                t = TOLERANCES[tol]
                delta = abs(float(a)-float(b))
                self.record(section, path, math.isfinite(float(a)) and math.isfinite(float(b))
                            and delta <= t["atol"] + t["rtol"] * abs(float(a)), delta=delta)
        else:
            self.record(section, path, type(a) is type(b) and a == b)

    def npz(self, a, b, section, relative, tol):
        with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
            self.record(section, relative + ".keys", set(x.files) == set(y.files))
            for name in sorted(set(x.files) & set(y.files)):
                aa, bb = x[name], y[name]
                path = relative + ":" + name
                if aa.shape != bb.shape or aa.dtype != bb.dtype:
                    self.record(section, path + ".shape_dtype", False)
                    continue
                if aa.dtype.kind in "fc":
                    t = TOLERANCES[tol]
                    valid = np.isfinite(aa) & np.isfinite(bb)
                    delta = np.abs(aa.astype(np.float64)-bb.astype(np.float64))
                    ok = valid & (delta <= t["atol"] + t["rtol"] * np.abs(aa))
                    finite = delta[np.isfinite(delta)]
                    md = float(finite.max()) if finite.size else None
                else:
                    ok = aa == bb
                    md = None
                failures = int(ok.size - np.count_nonzero(ok))
                self.record(section, path, failures == 0, count=ok.size, delta=md, failed=failures)


def compare_runs(baseline, candidate):
    baseline, candidate = Path(baseline).resolve(), Path(candidate).resolve()
    nbase, nnew = verify_seal(baseline), verify_seal(candidate)
    a, b = load(baseline/"manifest.json"), load(candidate/"manifest.json")
    dataset = a["source"]["dataset"]
    c = Comparison()
    for k in MANIFEST_FIELDS:
        c.compare(a[k], b[k], "manifest", k)
    for k in ("dataset", "ancestry", "filename", "observed_sha256", "rows_observed"):
        c.compare(a["source"][k], b["source"][k], "source_identity", k)
    for k in CORE_ENV:
        c.compare(a[k], b[k], "core_versions", k)
    c.compare(a.get("protocol"), b.get("protocol"), "manifest", "protocol")
    c.compare(load(baseline/"completion.json"), load(candidate/"completion.json"), "completion", "completion")
    c.record("independent_candidate", "distinct_directory", baseline != candidate)
    expected = expected_keys(a["version"])
    ra, rb = rows(baseline), rows(candidate)
    if set(ra) != expected or set(rb) != expected:
        raise ValueError("Baseline or candidate does not contain the exact full frozen experiment matrix.")
    # Exclude only provenance about the OPTIONAL old v04 cache, unrelated to the reproduced input.
    da, db = load(baseline/"data_audit.json"), load(candidate/"data_audit.json")
    da.pop("v04_accounting_crosscheck", None)
    db.pop("v04_accounting_crosscheck", None)
    c.compare(da, db, "data_accounting", "data_audit", "mass")
    c.compare(load(baseline/"holdout_audit.json"), load(candidate/"holdout_audit.json"),
              "holdout", "holdout_audit", "mass")
    c.npz(baseline/"holdout_memberships.npz", candidate/"holdout_memberships.npz",
          "holdout_arrays", "holdout_memberships", "population_weights")
    for seed in SEEDS:
        p = Path(f"seed_{seed}")
        sa, sb = load(baseline/p/"audit.json"), load(candidate/p/"audit.json")
        c.compare(sa, sb, "seed_design", str(p/"audit.json"), "scaler")
        c.npz(baseline/p/"groups.npz", candidate/p/"groups.npz", "seed_arrays", str(p/"groups.npz"), "population_weights")
        for scenario in SCENARIOS:
            f = p/scenario/"design.json"
            c.compare(load(baseline/f), load(candidate/f), "scenario_design", str(f))
            f = p/scenario/"partition.npz"
            c.npz(baseline/f, candidate/f, "partition_arrays", str(f), "population_weights")
        for model in MODELS:
            f = p/f"tuning_{model}.json"
            ta, tb = load(baseline/f), load(candidate/f)
            for k in ("lr", "objective"):
                c.compare(ta["selected"][k], tb["selected"][k], "tuning_decisions", str(f)+":"+k)
            c.compare(ta, tb, "tuning_tables", str(f), "score_or_trajectory")
    metric_rows = []
    gate_changes = 0
    comp01_changes = comp05_changes = 0
    per_method = defaultdict(list)
    for key in sorted(expected):
        seed, scenario, model, method = key
        rel = Path(f"seed_{seed}")/scenario/f"{model}_{method}.json"
        aa, bb = load(baseline/rel), load(candidate/rel)
        c.compare(aa["result"]["selected_round"], bb["result"]["selected_round"], "checkpoint_decisions", str(rel))
        for field in ("capped_test", "population_argmax", "calibrated_test"):
            # Test mass/counts and other metrics, but continuous scores/thresholds may vary
            # slightly. Exact discrete predictions and strict primary metrics are separate.
            c.compare(aa[field], bb[field], "test_records", str(rel)+":"+field, "mass")
        c.compare(aa["trajectory"], bb["trajectory"], "round_trajectories", str(rel), "score_or_trajectory")
        f = rel.with_name(rel.stem+"_predictions.npz")
        c.npz(baseline/f, candidate/f, "saved_predictions", str(f), "score_or_trajectory")
        # Compare exact strict alert decisions, not just latent scores/means.
        with np.load(baseline/f, allow_pickle=False) as za, np.load(candidate/f, allow_pickle=False) as zb:
            for j, point in enumerate(aa["calibrated_test"]):
                t0 = point["calibration"]["threshold"]
                t1 = bb["calibrated_test"][j]["calibration"]["threshold"]
                for field in ("calibration_score", "test_score"):
                    x, y = za[field] > t0, zb[field] > t1
                    diff = int(np.count_nonzero(x != y)) if x.shape == y.shape else max(x.size, y.size)
                    c.record("strict_alert_decisions", f"{rel}:{j}:{field}", diff == 0,
                             count=max(x.size, y.size),failed=diff)

        # Compare all metric-table columns (except timing); categorical and integer fields exact.
        c.record("csv_schema", str(rel), set(ra[key]) == set(rb[key]))
        for field in sorted(set(ra[key]) & set(rb[key]) - {"seconds"}):
            av, bv = ra[key][field], rb[key][field]
            if field in (*KEYS, "target_class", "fault_clients", "selected_round", "parameters",
                         "communication_payload_bytes", "reference_pairs", "reference_groups") or not av or not bv:
                c.compare(av, bv, "csv_identity", str(rel)+":"+field)
            else:
                kind = "metric" if field in PRIMARY else ("mass" if field.endswith("false_alerts") else "score_or_trajectory")
                c.compare(float(av), float(bv), "primary_metrics" if field in PRIMARY else "other_metrics",
                          str(rel)+":"+field, kind)
        rec = dict(zip(KEYS, key))
        rec.update({field+"_original": float(ra[key][field]) for field in PRIMARY})
        rec.update({field+"_retrained": float(rb[key][field]) for field in PRIMARY})
        rec.update({field+"_delta": float(rb[key][field])-float(ra[key][field]) for field in PRIMARY})
        rec.update(gate_original=gate(ra[key]), gate_retrained=gate(rb[key]))
        gate_changes += rec["gate_original"] != rec["gate_retrained"]
        for tag in ("01","05"):
            lim = .01 if tag == "01" else .05
            x = float(ra[key][f"fpr{tag}_test_fpr"]) <= lim + 1e-12
            y = float(rb[key][f"fpr{tag}_test_fpr"]) <= lim + 1e-12
            if tag == "01": comp01_changes += x != y
            else: comp05_changes += x != y
        metric_rows.append(rec)
        per_method[method].append(rec)
    c.record("operating_decisions","joint_gate_changes",gate_changes==0,failed=gate_changes,count=len(expected))
    c.record("operating_decisions","fpr01_compliance_changes",comp01_changes==0,failed=comp01_changes,count=len(expected))
    c.record("operating_decisions","fpr05_compliance_changes",comp05_changes==0,failed=comp05_changes,count=len(expected))
    # Compare paired contrast signs after the prespecified metric numerical tolerance.
    def sign(delta):
        return 1 if delta > 1e-8 else -1 if delta < -1e-8 else 0
    directions = []
    for treatment in ("qfort", "qfort_adaptive"):
        for control in sorted({k[3] for k in expected}-{treatment}):
            pairkeys = sorted(k[:3] for k in expected if k[3] == treatment)
            for field in PRIMARY:
                old = [float(ra[k+(treatment,)][field])-float(ra[k+(control,)][field]) for k in pairkeys]
                new = [float(rb[k+(treatment,)][field])-float(rb[k+(control,)][field]) for k in pairkeys]
                changed = sum(sign(a)!=sign(b) for a,b in zip(old,new))
                seed_changed = sum(sign(sum(a for a,k in zip(old,pairkeys) if k[0]==seed)/sum(k[0]==seed for k in pairkeys))
                                   !=sign(sum(b for b,k in zip(new,pairkeys) if k[0]==seed)/sum(k[0]==seed for k in pairkeys)) for seed in SEEDS)
                c.record("paired_directions",f"{treatment}:{control}:{field}",changed==0,count=len(old),failed=changed)
                c.record("paired_seed_directions",f"{treatment}:{control}:{field}",seed_changed==0,count=len(SEEDS),failed=seed_changed)
                directions.append({"treatment":treatment,"control":control,"metric":field,"changed_cell_directions":changed,"changed_seed_directions":seed_changed})
    summary = []
    for method, records in sorted(per_method.items()):
        row = {"method": method, "cells": len(records), "joint_original": sum(r["gate_original"] for r in records),
               "joint_retrained": sum(r["gate_retrained"] for r in records)}
        for f in PRIMARY:
            for suffix in ("_original", "_retrained", "_delta"):
                row[f+suffix] = sum(r[f+suffix] for r in records)/len(records)
            row[f+"_max_abs_delta"] = max(abs(r[f+"_delta"]) for r in records)
        summary.append(row)
    report = {"dataset": dataset, "version": a["version"], "cells": len(expected),
              "rounds": len(expected)*a["configuration"]["rounds"],
              "baseline_sealed_files": nbase, "candidate_sealed_files": nnew,
              "original_environment": {k:a[k] for k in CORE_ENV},
              "retrained_environment": {k:b[k] for k in CORE_ENV},
              "original_platform": a.get("platform"), "retrained_platform": b.get("platform"),
              "tolerances": TOLERANCES, "checks": dict(c.counts), "failures": dict(c.failures),
              "max_absolute_differences": dict(c.max_delta),
              "joint_gate_changes": int(gate_changes), "fpr01_compliance_changes":int(comp01_changes),
              "fpr05_compliance_changes":int(comp05_changes),
              "numeric_status": "PASS" if not c.failures else "DISCREPANCY",
              "paired_direction_checks": directions,
              "publication_eligible": False,
              "interpretation": "Comparison only. Independent training provenance must be established separately; no operational reliability claim."}
    return report, summary, metric_rows, c.examples


def write_csv(path, values):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        if values:
            w = csv.DictWriter(f, fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
        else:
            f.write("section,field,max_abs_delta\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    report, summary, metrics, examples = compare_runs(a.baseline,a.candidate)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    write_csv(a.out/"method_comparison.csv", summary)
    write_csv(a.out/"matched_primary_metrics.csv", metrics)
    write_csv(a.out/"discrepancy_examples.csv", examples)
    print(json.dumps({k:report[k] for k in ("dataset","cells","numeric_status","failures")},indent=2))
    # Nonzero is meaningful after all aggregate outputs are written.
    return 0 if report["numeric_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

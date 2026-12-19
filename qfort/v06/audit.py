"""Independent reconstruction of v0.6 archived scores and decision summaries."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qfort.v03.aggregation import capped_probability
from qfort.v05.audit import audit_run as audit_scores, close, require
from qfort.v02.io import read_json, write_json
from . import VERSION
from .aggregation import METHODS
from .protocol import (DATASET, PROFILE, SMOKE, PROFILE_NAME, HOLDOUT_SEED,
                       SMOKE_HOLDOUT_SEED, PROTOCOL, PUBLISHED_COUNTS,
                       MODELS, OPERATIONAL_GATE, PRIOR_STRESS)

KEYS = ["seed", "scenario", "model", "method"]


def check_round(method, row, counts):
    if method in {"trimmed_40", "circular_fedavg"}:
        require(row["weights"] is None and row["contribution_norms"] is None,
                "Nonlinear comparator mixture attribution must be null")
    elif method == "geomedian":
        w = np.asarray(row["weights"])
        norms = np.asarray(row["raw_norms"])
        require(np.all(w >= 0) and np.isclose(w.sum(), 1), "Geomedian mixture")
        close(row["contribution_norms"], (w * norms).tolist(), "Geomedian term norm")
        require(row["step_norm"] <= float(w @ norms) + 1e-9, "Geomedian norm")
    elif method == "qfort_anchor":
        expected = capped_probability(counts, min(1., 2/len(counts)))
        close(row["weights"], expected.tolist(), "Reference-free capped anchor")
        close(row["anchor_weights"], expected.tolist(), "Recorded anchor")


def audit_run(root):
    root = Path(root)
    manifest = read_json(root/"manifest.json")
    completion = read_json(root/"completion.json")
    smoke = manifest["profile"] == "smoke"
    require(manifest["protocol"] == PROTOCOL, "Frozen protocol mismatch")
    require(manifest["configuration"] == (SMOKE if smoke else PROFILE),
            "Frozen campaign profile mismatch")
    require(manifest["holdout_seed"] == (SMOKE_HOLDOUT_SEED if smoke else HOLDOUT_SEED),
            "Frozen holdout seed mismatch")
    require(completion["external"] == (not smoke), "External flag mismatch")
    if not smoke:
        require(manifest["profile"] == PROFILE_NAME and
                manifest["source"]["dataset"] == DATASET, "Independent acquisition source")
        require(read_json(root/"data_audit.json")["class_rows"] == PUBLISHED_COUNTS,
                "Publisher class accounting")
    return audit_scores(root, version=VERSION, methods=METHODS, extra_round_check=check_round)


def prior_precision(tpr, fpr, prior):
    if tpr is None or fpr is None:
        return None
    positive = prior*tpr + (1-prior)*fpr
    return prior*tpr/positive if positive else None


def operating_gate(fpr, tpr, rare):
    """Illustrative benchmark gate, not a validated deployment requirement."""
    return (fpr is not None and tpr is not None and rare is not None and
            fpr <= OPERATIONAL_GATE["fpr"] + 1e-12 and
            tpr >= OPERATIONAL_GATE["tpr"] and rare >= OPERATIONAL_GATE["rare_recall"])


def summarize(root, destination):
    """Called only after score reconstruction. Never uses test outcomes to tune."""
    root, destination = Path(root), Path(destination)
    frame = pd.read_csv(root/"metrics.csv")
    classes = sorted(read_json(root/"data_audit.json")["class_rows"])
    rows = []
    for key in frame[KEYS].itertuples(index=False, name=None):
        seed, scenario, model, method = key
        record = read_json(root/f"seed_{seed}"/scenario/f"{model}_{method}.json")
        target = classes.index(record["result"]["target_class"])
        for point in record["calibrated_test"]:
            for view in ("flow", "group_balanced", "ambiguous", "consistent"):
                metrics = point["test"][view]
                if metrics is None:
                    continue
                tpr, fpr, rare = (metrics[field] for field in ("tpr", "fpr", "rare_recall"))
                row = dict(zip(KEYS, key), view=view, target_fpr=point["calibration"]["target_fpr"],
                           calibration_fpr=point["calibration"]["calibration_fpr"],
                           actual_fpr=fpr, tpr=tpr, rare_recall=rare,
                           target_recall=metrics["per_class_recall"][target]
                              if target in metrics["supported_classes"] else None,
                           class_support=json.dumps(metrics["class_support"], separators=(",", ":")),
                           macro_f1=metrics["macro_f1"], precision=metrics["precision"],
                           estimated_rows=metrics["estimated_rows"],
                           point_compliant=None if fpr is None else fpr <= point["calibration"]["target_fpr"] + 1e-12,
                           joint_gate=operating_gate(fpr,tpr,rare) if point["calibration"]["target_fpr"] == .01 else None)
                for prior in PRIOR_STRESS:
                    row[f"precision_at_prior_{int(prior*100):02d}"]=prior_precision(tpr,fpr,prior)
                rows.append(row)
    table = pd.DataFrame(rows)
    destination.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination/"operating_points.csv",index=False,lineterminator="\n")
    primary = table[(table.view=="flow") & (table.target_fpr==.01)].copy()
    primary["joint_gate"] = primary["joint_gate"].astype(bool)
    primary["point_compliant"] = primary["point_compliant"].astype(bool)
    primary.groupby(["model","scenario","method"]).agg(
        runs=("seed","size"), compliant=("point_compliant","sum"), joint_pass=("joint_gate","sum"),
        mean_fpr=("actual_fpr","mean"), mean_tpr=("tpr","mean"), mean_rare=("rare_recall","mean"),
        mean_concentrated_recall=("target_recall","mean"), mean_macro_f1=("macro_f1","mean")
    ).reset_index().to_csv(destination/"joint_operating_summary.csv",index=False,lineterminator="\n")
    # Pair every control in the same source/seed/scenario/architecture cell.
    match = ["seed","scenario","model"]
    fields = match+["actual_fpr","tpr","rare_recall","target_recall","macro_f1","joint_gate","point_compliant"]
    adaptive = primary[primary.method=="qfort_adaptive"][fields]
    contrasts = []
    for comparator in METHODS:
        if comparator=="qfort_adaptive":
            continue
        pair=adaptive.merge(primary[primary.method==comparator][fields],on=match,
                            suffixes=("_adaptive","_control"),validate="one_to_one")
        pair.insert(len(match),"control",comparator)
        for metric in ("actual_fpr","tpr","rare_recall","target_recall","macro_f1"):
            pair["delta_"+metric]=pair[metric+"_adaptive"]-pair[metric+"_control"]
        # Success is descriptive; noncompliant cells never counted as favorable.
        pair["favorable_detection_tradeoff"]=(pair.point_compliant_adaptive &
            (pair.delta_tpr>.0) & (pair.delta_rare_recall>=.0) & (pair.delta_actual_fpr<=.0))
        contrasts.append(pair)
    pd.concat(contrasts,ignore_index=True).to_csv(destination/"paired_operating.csv",index=False,lineterminator="\n")
    decisions = []
    for method, group in primary.groupby("method"):
        decisions.append(dict(method=method,cells=len(group),compliant=int(group.point_compliant.sum()),
                              joint_gate_passes=int(group.joint_gate.sum()),
                              mean_actual_fpr=float(group.actual_fpr.mean()),
                              mean_tpr=float(group.tpr.mean()),
                              mean_rare_recall=float(group.rare_recall.mean())))
    # Gate status never automatically confers deployability or publication eligibility.
    write_json(destination/"decision.json",dict(gate=OPERATIONAL_GATE,method_results=decisions,
        independent_sources=0 if read_json(root/"manifest.json")["profile"]=="smoke" else 1,
        interpretation="Descriptive shared-holdout results. No automatic superiority, deployment, or publication claims.",
        publication_eligible=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    report=audit_run(a.run)
    summarize(a.run,a.out)
    write_json(Path(a.out)/"score_audit.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

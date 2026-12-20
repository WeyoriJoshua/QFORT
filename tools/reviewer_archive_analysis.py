"""Post-hoc descriptive statistics from the frozen Q-FORT metrics tables.

This does not train models, alter gates, or estimate inferential significance.
Run with the three metrics.csv files extracted from the original ZIPs.
"""
import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (101, 103, 107, 109, 113)
MODELS = ("mlp", "periodic", "quantum", "quantum_noent")
SCENARIOS = ("non_iid_clean", "concentrated_clean", "concentrated_missing",
             "reverse_missing", "noise_40_missing")
CORE = ("fedavg", "median", "reference", "qfort", "qfort_adaptive")
EXTRA = ("trimmed_40", "geomedian", "circular_fedavg", "qfort_anchor")
SOURCES = {
    "nf_cic_v2": ("b142c2d7946d4d0684983ce0399d72d4771dc4e8c9abc642274f9a4f84820bfa", CORE),
    "nf_ton_v2": ("2af115c53d010378a2a11bb35e33ac4900ba3e9675aad4d56062e0b4d94d65d8", CORE),
    "nf_bot_v2": ("c36974823f450432724f6cafbbf5de19c30e3e6116dddc68227fcf1e4d4f6330", CORE + EXTRA),
}
KEY = ["seed", "model", "scenario", "method"]
ENDPOINTS = ("population_macro_f1", "group_macro_f1", "fpr01_test_tpr",
             "fpr01_test_fpr", "fpr01_test_rare_recall")
EPS = 1e-8


def summarize(paths, out):
    seed_rows, method_rows, contrasts, timing = [], [], [], []
    for source, path in paths.items():
        sha, methods = SOURCES[source]
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{source}: not the frozen original metrics.csv")
        df = pd.read_csv(path)
        expected = set(product(SEEDS, MODELS, SCENARIOS, methods))
        if df.duplicated(KEY).any() or set(df[KEY].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"{source}: incomplete or duplicated matrix")
        if not np.isfinite(df[[*ENDPOINTS, "seconds"]].to_numpy()).all():
            raise ValueError(f"{source}: non-finite metric")
        for method, block in df.groupby("method", sort=True):
            for endpoint in ENDPOINTS:
                v = block[endpoint]
                method_rows.append(dict(dataset=source, method=method, metric=endpoint,
                    cells=len(v), mean=v.mean(), median=v.median(), q25=v.quantile(.25),
                    q75=v.quantile(.75), minimum=v.min(), maximum=v.max()))
        for model, block in df.groupby("model", sort=True):
            v = block.seconds
            timing.append(dict(dataset=source, model=model, cells=len(v), mean_seconds=v.mean(),
                  median_seconds=v.median(), q25_seconds=v.quantile(.25), q75_seconds=v.quantile(.75),
                  maximum_seconds=v.max(), summed_seconds=v.sum()))
        index = ["seed", "model", "scenario"]
        for method in ("qfort", "qfort_adaptive"):
            for baseline in ("fedavg", "median", "reference"):
                a = df[df.method == method].set_index(index).sort_index()
                b = df[df.method == baseline].set_index(index).sort_index()
                assert a.index.equals(b.index)
                for endpoint in ENDPOINTS:
                    delta = a[endpoint] - b[endpoint]
                    means = delta.groupby(level="seed").mean()
                    for seed, mean in means.items():
                        seed_rows.append(dict(dataset=source, method=method, comparator=baseline,
                            metric=endpoint, seed=seed, mean_difference=mean,
                            matched_cells_per_seed=len(delta.loc[seed])))
                    contrasts.append(dict(dataset=source, method=method, comparator=baseline,
                        metric=endpoint, cells=len(delta), difference_mean=delta.mean(),
                        difference_median=delta.median(), higher_cells=int((delta > EPS).sum()),
                        lower_cells=int((delta < -EPS).sum()), near_equal_cells=int((abs(delta)<=EPS).sum()),
                        higher_seed_means=int((means>EPS).sum()), lower_seed_means=int((means< -EPS).sum()),
                        near_equal_seed_means=int((abs(means)<=EPS).sum())))
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("seed_level_contrasts.csv", seed_rows),
                           ("method_distributions.csv", method_rows),
                           ("paired_summary.csv", contrasts),
                           ("simulator_timing.csv", timing)):
        pd.DataFrame(rows).to_csv(out / filename, index=False, float_format="%.12g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for dataset in SOURCES: p.add_argument("--" + dataset, required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    summarize({s: getattr(args, s) for s in SOURCES}, args.out)

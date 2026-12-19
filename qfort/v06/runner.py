"""Run the single frozen confirmation matrix, retaining all v0.5 controls."""
import argparse

from qfort.v04.runner import reference_scores as historical_reference
from qfort.v05.runner import run as run_matched
from . import VERSION
from .aggregation import METHODS, aggregate
from .protocol import (DATASET, PROFILE, SMOKE, PROFILE_NAME, HOLDOUT_SEED,
                       SMOKE_HOLDOUT_SEED, PROTOCOL, validate_store)


def reference_scores(model, states, base, xr, yr, classes, method, cfg):
    if method in {"trimmed_40", "geomedian", "circular_fedavg", "qfort_anchor"}:
        method = "median"  # empty evidence; no use of reference labels
    return historical_reference(model, states, base, xr, yr, classes, method, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dataset", choices=[DATASET])
    sources.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_matched(args, methods=METHODS, version=VERSION,
                profile_override=SMOKE if args.synthetic else PROFILE,
                profile_name=PROFILE_NAME,
                holdout_seed=SMOKE_HOLDOUT_SEED if args.synthetic else HOLDOUT_SEED,
                interpretation=PROTOCOL["interpretation"],
                aggregate_fn=aggregate, reference_fn=reference_scores,
                protocol_metadata=PROTOCOL, store_validator=validate_store,
                show_metrics=False)


if __name__ == "__main__":
    main()

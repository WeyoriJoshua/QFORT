"""Verify and stage aggregate-only complete v0.6 acquisition results."""
import argparse
import re
import shutil
from pathlib import Path

from qfort.v02.io import read_json, seal, verify, write_json
from .audit import audit_run, summarize
from .protocol import PROFILE_NAME

TOP_LEVEL = {"manifest.json","data_audit.json","quantum_parity.json","holdout_audit.json",
             "metrics.csv","summary.csv","paired_comparisons.csv","paired_seed_summary.csv",
             "completion.json","sha256.json"}


def stage(run, name):
    if not re.fullmatch(r"v06_nf_bot_v2_[A-Za-z0-9_.-]+",name):
        raise ValueError("Invalid v0.6 bundle name")
    run = Path(run).resolve()
    manifest = read_json(run/"manifest.json")
    if manifest["profile"] != PROFILE_NAME:
        raise ValueError("Smoke outputs are never publication bundles")
    report = audit_run(run)
    target = Path("published_results")/name
    if target.exists():
        verify(target)
        if read_json(target/"original_run_sha256.json") != read_json(run/"sha256.json"):
            raise ValueError("Curated bundle matches a different archive")
        print(f"Existing verified staged bundle: {target}")
        return
    try:
        target.mkdir(parents=True)
        for path in sorted(run.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(run)
            if (len(rel.parts)==1 and rel.name in TOP_LEVEL) or (
                    re.fullmatch(r"seed_\d+",rel.parts[0]) and path.suffix==".json"):
                dest=target/("original_run_sha256.json" if rel.name=="sha256.json" else rel)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,dest)
        summarize(run,target)
        write_json(target/"score_audit.json",report)
        seal(target)
        verify(target)
    except Exception:
        shutil.rmtree(target,ignore_errors=True)
        raise
    print(f"Verified curated v0.6 results: {target}; scientific verdict remains pending")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True)
    p.add_argument("--name",required=True)
    a=p.parse_args()
    stage(a.run,a.name)


if __name__=="__main__":
    main()

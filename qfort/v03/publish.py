"""Stage aggregate-only v0.3 results (never NPZ memberships or raw traffic)."""
import argparse
import re
import shutil
from pathlib import Path

from qfort.v02.io import read_json, seal, verify


def stage(run, name):
    if not re.fullmatch(r"v03_[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Invalid v0.3 bundle name")
    run=Path(run).resolve()
    verify(run)
    manifest=read_json(run/"manifest.json")
    completion=read_json(run/"completion.json")
    if manifest["version"]!="0.3.0" or manifest["profile"]!="development":
        raise ValueError("Only completed v0.3 development runs can be staged")
    if completion["new_runs"]!=552 or completion["comparison_runs"]!=576:
        raise ValueError("Incomplete development matrix")
    target=Path("published_results")/name
    target.mkdir(parents=True,exist_ok=False)
    permitted={"manifest.json","data_audit.json","quantum_parity.json","metrics.csv",
               "summary.csv","paired_fedavg.csv","paired_seed_summary.csv",
               "diagnostic_summary.csv","completion.json","sha256.json"}
    for path in sorted(run.rglob("*")):
        if not path.is_file():
            continue
        rel=path.relative_to(run)
        if (len(rel.parts)==1 and path.name in permitted) or (
                rel.parts[0].startswith("seed_") and path.suffix==".json"):
            dest=target/rel
            if rel.as_posix()=="sha256.json":
                dest=target/"original_run_sha256.json"
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    seal(target);verify(target)
    print(f"Verified curated results at {target}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True)
    p.add_argument("--name",required=True)
    args=p.parse_args()
    stage(args.run,args.name)


if __name__=="__main__":
    main()

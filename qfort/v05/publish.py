"""Stage aggregate-only ambiguity-inclusive development records after hash verification."""
import argparse
import re
import shutil
from pathlib import Path
from qfort.v02.io import read_json, seal, verify, write_json
from .audit import audit_run


def stage(run,name):
    if not re.fullmatch(r"v05_[A-Za-z0-9][A-Za-z0-9_.-]*",name):
        raise ValueError("Invalid bundle name")
    run=Path(run).resolve()
    verify(run)
    m=read_json(run/"manifest.json")
    c=read_json(run/"completion.json")
    if m["version"]!="0.5.0" or m["profile"]!="ambiguity_inclusive_development" or not c["external"]:
        raise ValueError("Not an ambiguity-inclusive development")
    if m["expected_runs"]!=500 or c["runs"]!=500 or c["rounds"]!=12500:
        raise ValueError("Incomplete matrix")
    report=audit_run(run)
    target=Path("published_results")/name
    target.mkdir(parents=True,exist_ok=False)
    allowed={"manifest.json","data_audit.json","quantum_parity.json","holdout_audit.json",
             "metrics.csv","summary.csv","paired_comparisons.csv","paired_seed_summary.csv",
             "completion.json","sha256.json"}
    for path in sorted(run.rglob("*")):
        if not path.is_file():
            continue
        rel=path.relative_to(run)
        if (len(rel.parts)==1 and rel.name in allowed) or (
                re.fullmatch(r"seed_\d+",rel.parts[0]) and path.suffix==".json"):
            dest=target/("original_run_sha256.json" if rel.name=="sha256.json" else rel)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    write_json(target/"score_audit.json",report)
    seal(target);verify(target)
    print(f"Verified curated results at {target}; independent scientific audit still required.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True);p.add_argument("--name",required=True)
    a=p.parse_args();stage(a.run,a.name)


if __name__=="__main__":
    main()

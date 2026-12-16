"""Stage a checksum-verified portable summary; never stage raw data or memberships."""
import argparse
import re
import shutil
from pathlib import Path
from .io import verify,seal


def stage(run,name):
    if not re.fullmatch(r"v02_[A-Za-z0-9][A-Za-z0-9_.-]*",name):
        raise ValueError("Bundle name must start with v02_")
    run=Path(run).resolve()
    verify(run)
    target=Path("published_results")/name
    target.mkdir(parents=True,exist_ok=False)
    allowed={"manifest.json","data_audit.json","quantum_parity.json","identifiability_control.json","metrics.csv","summary.csv","sha256.json"}
    for p in sorted(run.rglob("*")):
        if not p.is_file():
            continue
        rel=p.relative_to(run)
        if (len(rel.parts)==1 and p.name in allowed) or (
                rel.parts[0].startswith("seed_") and p.suffix==".json"):
            dest=target/rel
            if rel.as_posix()=="sha256.json":
                dest=target/"original_run_sha256.json"
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dest)
    seal(target)
    verify(target)
    print(f"Verified and staged {target}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    p.add_argument("--name",required=True)
    a=p.parse_args()
    stage(a.run,a.name)


if __name__=="__main__":
    main()

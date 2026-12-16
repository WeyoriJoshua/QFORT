"""Verify a completed local run and stage a small reproducibility bundle.

No raw data, partition membership, direct download credentials or model weights
are copied. Review the staged bundle before committing it.
"""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stage(run, target):
    run = Path(run).resolve()
    target = Path(target)
    expected = json.loads((run / "sha256.json").read_text())
    actual = {str(p.relative_to(run)).replace("\\", "/"): digest(p)
              for p in run.rglob("*") if p.is_file() and p.name != "sha256.json"}
    normalised = {k.replace("\\", "/"): v for k, v in expected.items()}
    if actual != normalised:
        raise ValueError("Incomplete run or checksum mismatch")
    manifest = json.loads((run / "manifest.json").read_text())
    source = manifest.get("source", {})
    # Drop URLs supplied at runtime (could be signed or credential-bearing).
    source.pop("direct_url", None)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", target.name) or target.exists():
        raise ValueError("Choose a new, simple result bundle name")
    target.mkdir(parents=True)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for name in ("metrics.csv", "metrics.jsonl"):
        shutil.copyfile(run / name, target / name)
    for path in run.glob("seed_*_cell_*"):
        dest = target / path.name
        dest.mkdir()
        # The audit contains aggregate diagnostics, not raw records.
        shutil.copyfile(path / "audit.json", dest / "audit.json")
        for trajectory in path.glob("*_trajectory.json"):
            shutil.copyfile(trajectory, dest / trajectory.name)
    (target / "original_run_sha256.json").write_text(json.dumps(normalised, indent=2))
    bundle = {p.relative_to(target).as_posix(): digest(p)
              for p in sorted(target.rglob("*")) if p.is_file()}
    (target / "bundle_sha256.json").write_text(json.dumps(bundle, indent=2))
    print(f"Verified {len(actual)} source files; staged {len(bundle)} bundle files in {target}")
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        parser.error("Invalid bundle name")
    stage(args.run, Path("published_results") / args.name)


if __name__ == "__main__":
    main()

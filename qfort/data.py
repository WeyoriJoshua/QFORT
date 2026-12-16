"""Dataset registry, import and provenance checks."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((ROOT / "data/sources.json").read_text())
RAW = ROOT / "data/raw"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def import_data(dataset, file=None, url=None, expected=None):
    if (file is None) == (url is None):
        raise ValueError("Provide exactly one of file or url")
    if url and (not url.startswith("https://") or not expected):
        raise ValueError("Direct downloads require HTTPS and an independently supplied SHA-256")
    if expected and (len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected)):
        raise ValueError("Invalid SHA-256")
    entry = REGISTRY[dataset]
    folder = RAW / dataset
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / entry["filename"]
    manifest = folder / "manifest.json"
    if target.exists() or manifest.exists():
        raise FileExistsError("Existing dataset import; verify rather than overwrite")
    tmp = target.with_suffix(".part")
    try:
        if file:
            shutil.copyfile(file, tmp)
        else:
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as dest:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Non-HTTPS redirect")
                shutil.copyfileobj(response, dest)
        digest = sha256(tmp)
        if expected and digest != expected.lower():
            raise ValueError("SHA-256 mismatch")
        import pandas as pd
        cols = pd.read_csv(tmp, nrows=0).columns
        if not {"Label", "Attack"}.issubset(cols):
            raise ValueError("Expected NetFlow CSV with Label and Attack columns")
        count = sum(len(chunk) for chunk in pd.read_csv(tmp, usecols=["Label"], chunksize=250000))
        if count != entry["rows"]:
            raise ValueError(f"Row count mismatch: {count} != {entry['rows']}")
        tmp.rename(target)
        record = dict(entry, dataset=dataset, observed_sha256=digest,
                      expected_sha256=expected, rows_observed=count,
                      hash_status="matched_supplied_hash" if expected else "local_fingerprint_only",
                      imported_at=datetime.now(timezone.utc).isoformat(),
                      direct_url=url)
        manifest.write_text(json.dumps(record, indent=2))
        return record
    finally:
        tmp.unlink(missing_ok=True)


def verified_path(dataset):
    entry = REGISTRY[dataset]
    path = RAW / dataset / entry["filename"]
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if manifest["dataset"] != dataset or sha256(path) != manifest["observed_sha256"]:
        raise ValueError("Dataset integrity verification failed")
    return path, manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["sources", "import", "verify"])
    p.add_argument("--dataset", choices=REGISTRY)
    p.add_argument("--file")
    p.add_argument("--url")
    p.add_argument("--sha256")
    a = p.parse_args()
    if a.action == "sources":
        print(json.dumps(REGISTRY, indent=2))
    elif not a.dataset:
        p.error("--dataset required")
    elif a.action == "import":
        print(json.dumps(import_data(a.dataset, a.file, a.url, a.sha256), indent=2))
    else:
        print(json.dumps(verified_path(a.dataset)[1], indent=2))


if __name__ == "__main__":
    main()

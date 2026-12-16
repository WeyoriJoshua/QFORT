"""Portable atomic outputs and byte-level verification."""
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def inventory(root, exclude="sha256.json"):
    root = Path(root)
    return {p.relative_to(root).as_posix(): digest(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() != exclude}


def seal(root):
    write_json(Path(root) / "sha256.json", inventory(root))


def verify(root):
    root = Path(root)
    if read_json(root / "sha256.json") != inventory(root):
        raise ValueError("Run inventory mismatch")

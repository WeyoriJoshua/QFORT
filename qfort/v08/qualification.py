"""Fail-closed qualification for group-disjoint row-level experiments."""
import numpy as np


def qualify_roles(groups, roles):
    """Require unique row membership and no feature group shared across roles."""
    g = np.asarray(groups)
    if g.ndim != 1 or g.dtype.kind not in "iu":
        raise ValueError("Integer group identifiers required")
    seen = set()
    result = {}
    for name, ids in roles.items():
        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
            raise ValueError("Nonempty integer role indices required")
        if (ids < 0).any() or (ids >= len(g)).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("Invalid or repeated row index")
        current = set(g[ids].tolist())
        if seen & current:
            raise ValueError("Feature group shared across roles: "+name)
        seen.update(current)
        result[name] = {"rows":len(ids),"groups":len(current)}
    return result


def qualify_unique_training_groups(groups, ids):
    """Row allocator is eligible only when each selected group occurs once."""
    ids = np.asarray(ids)
    report = qualify_roles(groups, {"train":ids})["train"]
    if report["rows"] != report["groups"]:
        raise ValueError("Row allocation would risk splitting feature groups")
    return report

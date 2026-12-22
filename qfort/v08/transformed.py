"""Exact model-input collision audit for selected role populations."""
import numpy as np
from sklearn.preprocessing import StandardScaler

def transform_roles(roles):
    if "train" not in roles:
        raise ValueError("Training role required")
    scaler=StandardScaler().fit(np.asarray(roles["train"],dtype=np.float64))
    result={}
    seen=set()
    for name,raw in roles.items():
        z=np.ascontiguousarray(scaler.transform(np.asarray(raw,dtype=np.float64)),dtype=np.float32)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite transformed features")
        z[z==0]=0
        keys={row.tobytes() for row in z}
        if len(keys)!=len(z):
            raise ValueError("Within-role transformed collision: "+name)
        if seen.intersection(keys):
            raise ValueError("Cross-role transformed collision: "+name)
        seen.update(keys)
        result[name]=z
    return result,scaler

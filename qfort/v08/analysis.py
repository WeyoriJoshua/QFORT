"""Corpus-specific paired factorial contrasts; no pooled-cell inference."""
import numpy as np
from .statistics import paired_summary

def interactions(summary):
    rows=summary["rows"]
    index={tuple(r["key"]):r["metrics"] for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Duplicate cell")
    seeds=sorted({k[0] for k in index})
    methods=sorted({k[3] for k in index})
    out=[]
    for method in methods:
        for fault in (0,2):
            for metric in ("target_loss","macro_f1","rare_recall"):
                def value(seed,share,coverage):
                    if method in summary["reference_independent_reuse"]:
                        coverage=0.
                    m=index[(seed,share,fault,method,coverage)]
                    if metric=="target_loss":
                        return m[metric]
                    if metric=="macro_f1":
                        return m["raw"][metric]
                    return m["operating_points"][0]["test"][metric]
                d=[(value(s,1.,0.)-value(s,1.,1.))-(value(s,.1,0.)-value(s,.1,1.)) for s in seeds]
                result=paired_summary(d,np.zeros(len(d))) if len(d)>1 else {"n_seeds":1,"mean_difference":float(d[0]),"seed_differences":d}
                out.append({"method":method,"fault_count":fault,"metric":metric,"seeds":seeds,"contrast":result})
    return out

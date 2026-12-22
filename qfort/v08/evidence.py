"""Structural audit of sealed campaign evidence (not prediction recomputation)."""
from pathlib import Path
from qfort.v02.io import read_json,digest,verify
from .analysis import interactions

def audit(root):
    root=Path(root)
    verify(root)
    manifest=read_json(root/"manifest.json")
    summary=read_json(root/"summary.json")
    keys=manifest["keys"]
    if len({tuple(k) for k in keys})!=len(keys):
        raise ValueError("Duplicate manifest key")
    if summary["distinct_cells"]!=len(keys) or len(summary["rows"])!=len(keys):
        raise ValueError("Incomplete summary")
    expected=set()
    for i,key in enumerate(keys):
        path=root/"cells"/f"{i:05d}.json"
        check=path.with_suffix(".sha256.json")
        pred=path.with_suffix(".npz")
        expected.update([path.name,check.name,pred.name])
        if read_json(check)!={"cell":digest(path),"predictions":digest(pred)}:
            raise ValueError("Cell digest mismatch")
        row=read_json(path)
        from .predictions import recompute
        if recompute(pred,len(manifest["classes"]),manifest["classes"].index("benign"),manifest["target"])!=row["metrics"]:
            raise ValueError("Prediction metric mismatch")
        if row["key"]!=key or summary["rows"][i]!={"key":key,"metrics":row["metrics"]}:
            raise ValueError("Cell summary mismatch")
        if [r["round"] for r in row["trace"]]!=list(range(1,manifest["rounds"]+1)):
            raise ValueError("Round trace mismatch")
        if len(row["fault_clients"])!=key[2] or 0 in row["fault_clients"]:
            raise ValueError("Invalid fault assignment")
        if sum(row["target_counts"])!=100 or row["target_counts"][0]!=round(100*key[1]):
            raise ValueError("Concentration mismatch")
        if sum(row["reference_counts"])!=300 or row["reference_counts"][manifest["target"]]!=round(40*key[4]):
            raise ValueError("Reference mismatch")
    if {p.name for p in (root/"cells").iterdir()}!=expected:
        raise ValueError("Unexpected cell inventory")
    return {"structural_audit":True,"cells":len(keys),"rounds":len(keys)*manifest["rounds"],"interactions":interactions(summary),"prediction_recomputed":True}

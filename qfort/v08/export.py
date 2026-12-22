"""Allowlisted aggregate export after private prediction audit."""
import argparse
from pathlib import Path
from qfort.v02.io import read_json,write_json,seal,verify
from .evidence import audit
from .campaign import matrix,PRIMARY
from .real_qualification import SEEDS

def export(root,out):
    root,out=Path(root),Path(out)
    report=audit(root)
    manifest=read_json(root/"manifest.json")
    if manifest["identity"]["mode"]!="full" or manifest["rounds"]!=25 or manifest["keys"]!=[list(k) for k in matrix(SEEDS,PRIMARY+("median","geomedian"))]:
        raise ValueError("Not the fixed full campaign")
    if out.exists():
        raise ValueError("Export destination already exists")
    out.mkdir(parents=True)
    summary=read_json(root/"summary.json")
    write_json(out/"summary.json",summary)
    write_json(out/"audit.json",report)
    write_json(out/"manifest.json",manifest)
    diagnostics=[]
    for i,key in enumerate(manifest["keys"]):
        row=read_json(root/"cells"/f"{i:05d}.json")
        rounds=[]
        for r in row["trace"]:
            a=r["aggregation"]
            norms=a.get("effective_contribution_norms")
            w=a.get("weights")
            rounds.append({"round":r["round"],"specialist_weight":a.get("specialist_weight"),
                           "specialist_contribution_norm":None if norms is None else norms[0],
                           "byzantine_weight":None if w is None else sum(w[j] for j in row["fault_clients"]),
                           "byzantine_contribution_norm_sum":None if norms is None else sum(norms[j] for j in row["fault_clients"]),
                           "removal":r["removal"]})
        diagnostics.append({"key":key,"rounds":rounds})
    write_json(out/"diagnostics.json",diagnostics)
    seal(out);verify(out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();export(a.run,a.out)

import argparse
from pathlib import Path
from qfort.v02.io import read_json,write_json,seal,verify
from .launch import audit
from qfort.v08.statistics import paired_summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--out");a=p.parse_args()
    root=Path(a.run);report=audit(root)
    if a.out:
        if report["mode"]!="full": raise ValueError("Full required")
        rows=read_json(root/"summary.json")["rows"];groups={}
        for r in rows: groups.setdefault(tuple(r["key"][1:]),[]).append(r)
        contrasts=[]
        for key,rs in groups.items():
            share,obj,method,nfault,attack,coverage,kind=key
            control=groups.get((share,"balanced_sampling" if obj=="oracle_sampling" else "ce",method,nfault,attack,0.,kind))
            if obj=="ce": control=groups.get((share,obj,"fedavg",nfault,attack,0.,kind))
            if control is None or (obj=="ce" and method=="fedavg"): continue
            a1=sorted(rs,key=lambda r:r["key"][0]);b1=sorted(control,key=lambda r:r["key"][0])
            for field in ("macro_f1","rare_recall","fpr","tpr"):
                vals=lambda rr:[r["metrics"]["operating_points"][0]["test"][field] for r in rr]
                contrasts.append({"key":list(key),"metric":field,"control_key":control[0]["key"][1:],"difference":paired_summary(vals(a1),vals(b1))})
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        for name in ("manifest.json","summary.json"): write_json(out/name,read_json(root/name))
        write_json(out/"audit.json",report);write_json(out/"contrasts.json",contrasts);seal(out);verify(out)
    print(report)
if __name__=="__main__": main()

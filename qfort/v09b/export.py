import argparse
from pathlib import Path
from qfort.v02.io import read_json,write_json,seal,verify
from qfort.v08.statistics import paired_summary
from .launch import audit
from .training import METHODS
from qfort.v08.real_qualification import SEEDS,SHARES

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--out");p.add_argument("--require-pilot",action="store_true");a=p.parse_args()
    root=Path(a.run);report=audit(root)
    if a.require_pilot and report["mode"]!="pilot": raise ValueError("Pilot required")
    if a.out:
        if report["mode"]!="full": raise ValueError("Full required")
        rows=read_json(root/"summary.json")["rows"];index={tuple(r["key"]):r for r in rows}
        contrasts=[]
        for share in SHARES:
            for method in METHODS:
                for metric in ("macro_f1","rare_recall","fpr","tpr"):
                    def values(central):
                        return [index[s,share,method,central]["metrics"]["operating_points"][0]["test"][metric] for s in SEEDS]
                    contrasts.append({"share":share,"method":method,"metric":metric,"fed_minus_serial":paired_summary(values(False),values(True))})
        out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
        for name in ("manifest.json","summary.json"): write_json(out/name,read_json(root/name))
        write_json(out/"audit.json",report);write_json(out/"contrasts.json",contrasts);seal(out);verify(out)
    print(report)
if __name__=="__main__": main()

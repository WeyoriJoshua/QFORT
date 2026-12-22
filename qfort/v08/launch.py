"""Standalone qualified pilot and fixed-design campaign."""
import argparse
import time
from pathlib import Path
import torch
from qfort.v02.io import write_json
from qfort.v05.data import outer_split
from .campaign import run,prepare
from .provenance import identity
from .evidence import audit
from .real_qualification import SEEDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["nf_bot_v2","ciciot2023"],required=True)
    p.add_argument("--csv-dir")
    p.add_argument("--cache")
    p.add_argument("--out",required=True)
    p.add_argument("--mode",choices=["pilot","controls","full"],default="pilot")
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    if a.dataset=="nf_bot_v2":
        from qfort.v05.data import load_store
        from qfort.v06.protocol import validate_store,HOLDOUT_SEED
        store,source=load_store(a.dataset)
        validate_store(store,source)
    else:
        if not a.csv_dir or not a.cache:
            p.error("CICIoT2023 requires --csv-dir and --cache")
        from qfort.v07.data import source_files,fingerprint_source,load_store,validate_headers,identify_layout
        from qfort.v07.protocol import HOLDOUT_SEED
        paths=source_files(a.csv_dir)
        validate_headers(paths,identify_layout(paths))
        source=fingerprint_source(paths)
        store=load_store(paths,source,"rich",a.cache)
    splits=outer_split(store,seed=HOLDOUT_SEED)
    import numpy as np
    h=store.hist[splits["train"]]
    counts=np.count_nonzero(h[np.count_nonzero(h,axis=1)==1],axis=0)
    target=min((c for c in range(len(store.classes)) if store.classes[c]!="benign"),key=lambda c:(counts[c],c))
    for seed in SEEDS:
        prepare(store,splits,seed,target)
        print("Transformed role qualification",seed,flush=True)
    ident=identity(source,a.dataset)
    ident.update(mode=a.mode,threads=2,deterministic=True)
    root=Path(a.out)
    from .campaign import PRIMARY
    methods=("median","geomedian") if a.mode=="controls" else PRIMARY+("median","geomedian") if a.mode=="full" else PRIMARY
    run(store,splits,root,ident,seeds=SEEDS if a.mode=="full" else (101,),methods=methods,rounds=25 if a.mode=="full" else 2)
    report=audit(root)
    report.update(mode=a.mode,publication_eligible=False,elapsed_seconds=time.perf_counter()-start,private_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
    write_json(root.parent/(root.name+"_audit.json"),report)
    print(report,flush=True)

if __name__=="__main__":
    main()

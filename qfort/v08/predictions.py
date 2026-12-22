"""Private score evidence; never include in public aggregate archives."""
import os
from pathlib import Path
import numpy as np

def save_predictions(path,cal,test,yc,yt):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".npz.part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,cal=cal,test=test,yc=yc,yt=yt)
    os.replace(tmp,path)

def recompute(path,classes,benign,target):
    from .campaign import operational
    with np.load(path,allow_pickle=False) as a:
        return operational(a["cal"],a["test"],a["yc"],a["yt"],classes,benign,target)

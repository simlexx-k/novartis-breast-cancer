"""Recreate the registry branch in isolated, label-free validation directories."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from features import ID, TARGETS, HISTORY, VISITS
from peak_reference import SOURCE, SOURCE_SHA
from v19_capture import combine

ROOT = Path("data/raw")


def write_fold(folder, root, fit, val):
    if not fit.is_unique or not val.is_unique or len(fit.intersection(val)):
        raise ValueError("Overlapping split")
    def read(path):
        return pd.read_csv(path,dtype=str,keep_default_na=False)
    p = read(root/"train.csv").set_index(ID)
    if not p.index.is_unique or set(p.index)!=set(fit).union(val):
        raise ValueError("Unexpected training IDs")
    for split,ids in [("train",fit),("test",val)]:
        (folder/split).mkdir()
        data = p.loc[ids]
        if split=="test":
            data = data.drop(columns=TARGETS)
        data.to_csv(folder/f"{split}.csv")
    pd.DataFrame({ID:val,"prediction":0.}).to_csv(folder/"sample_submission.csv",index=False)
    for name in (*VISITS,*HISTORY):
        block = read(root/"train"/f"{name}.csv")
        if not block[ID].isin(p.index).all() or set(TARGETS).intersection(block):
            raise ValueError("Invalid side table")
        for split,ids in [("train",fit),("test",val)]:
            block.loc[block[ID].isin(ids)].to_csv(folder/split/f"{name}.csv",index=False)


def replay(fit, val, cache, weights):
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    key = hashlib.sha256(json.dumps([list(fit),list(val)]).encode()).hexdigest()
    path = cache/f"{key}.csv"
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_fold(folder,ROOT,fit,val)
            (folder/"worker.py").write_bytes(Path(__file__).with_name("v19_capture.py").read_bytes())
            (folder/"reference.py").write_bytes(SOURCE.read_bytes())
            (folder/"weights.json").write_text(json.dumps(weights))
            with (cache/f"{key}.log").open("w") as log:
                job = subprocess.run([sys.executable,"worker.py",SOURCE_SHA],cwd=tmp,
                                     stdout=log,stderr=subprocess.STDOUT)
            if job.returncode:
                log_path = cache/f"{key}.log"
                lines = log_path.read_text(errors="replace").splitlines()
                reason = lines[-1][:400] if lines else f"exit {job.returncode}"
                raise RuntimeError(f"V13 registry replay failed. {reason}\nSee {log_path}")
            tmpfile = path.with_suffix(".tmp")
            tmpfile.write_bytes((folder/"terms.csv").read_bytes())
            tmpfile.replace(path)
    frame = pd.read_csv(path,dtype={ID:str},converters={k:float for k in [*weights,"reference"]}).set_index(ID)
    if (not frame.index.equals(val) or not np.isfinite(frame.to_numpy()).all()
            or not combine(frame,weights).equals(frame.reference)):
        raise ValueError("Stale or mismatched component cache")
    return frame

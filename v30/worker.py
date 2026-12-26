"""Isolated exact V13 worker for strict subsets; usable in the Kaggle notebook."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

ID="USUBJID"
CAPTURE="v24_trial_terms.csv"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key_of(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def partition(fit,query,eligible):
    if (any(not a.is_unique or a.hasnans for a in (fit,query,eligible))
            or not len(fit) or not len(query) or len(fit.intersection(query))
            or set(fit).union(query)!=set(eligible)):
        raise ValueError("Invalid nested fold partition")


def write_fold(engine,root,folder,fit,query,eligible):
    partition(fit,query,eligible)
    def read(path): return pd.read_csv(path,dtype=str,keep_default_na=False)
    p=read(root/"train.csv").set_index(ID)
    if (not p.index.is_unique or not set(eligible).issubset(p.index)
            or not pd.to_numeric(p.STUDYTYPE,errors="raise").eq(2).all()):
        raise ValueError("Invalid nested registry source")
    for name,ids in (("train",fit),("test",query)):
        (folder/name).mkdir()
        t=p.loc[ids].copy()
        if name=="test":
            t=t.drop(columns=engine.TARGETS)
            t["STUDYTYPE"]="1"
        t.to_csv(folder/f"{name}.csv",index_label=ID)
    pd.DataFrame({ID:query,"prediction":0.}).to_csv(folder/"sample_submission.csv",index=False)
    for name in (*engine.VISITS,*engine.HISTORY):
        t=read(root/"train"/f"{name}.csv")
        if not t[ID].isin(p.index).all() or set((*engine.TARGETS,"STUDYTYPE")).intersection(t):
            raise ValueError("Invalid nested side table")
        for split,ids in (("train",fit),("test",query)):
            t.loc[t[ID].isin(ids)].to_csv(folder/split/f"{name}.csv",index=False)


def capture(engine,root,source,bundle,fit,query,eligible,cache,signature,reader,allow_fit=True):
    partition(fit,query,eligible)
    key=key_of(dict(signature=signature,fit=fit.tolist(),query=query.tolist()))
    path=Path(cache)/f"{key}.csv";meta=path.with_suffix(".json")
    expected=dict(key=key,signature=signature,fit_n=len(fit),query_n=len(query))
    if path.is_file() or meta.is_file():
        if not path.is_file() or not meta.is_file():
            raise ValueError(f"Incomplete V30 cache {path}; inspect/remove only that incomplete entry")
        saved=json.loads(meta.read_text())
        if saved!={**expected,"sha256":sha(path)}: raise ValueError("V30 capture digest mismatch")
        return reader.read_capture(path,query),True,sha(path)
    if not allow_fit: raise FileNotFoundError(f"Required V30 capture missing: {path}")
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    root=Path(root).resolve();bundle=Path(bundle).resolve()
    start=perf_counter()
    with tempfile.TemporaryDirectory(prefix="v30_inner_") as temp:
        folder=Path(temp)
        write_fold(engine,root,folder,fit,query,eligible)
        local=folder/"pfn_bundle";local.mkdir()
        for name in ("survivalpfn_v0.1.pt","survivalpfn-inference"):
            (local/name).symlink_to((bundle/name).resolve(),target_is_directory=name.endswith("inference"))
        script=folder/"reference.py";script.write_text(source)
        env=os.environ.copy()
        env.update(NBC_DATA=str(folder),TMPDIR=str(folder),NOVARTIS_PFN_PATH=str(local),
            NOVARTIS_PFN_RUNTIME=str(folder),V13_V1_REPEATS="10",V13_DH_REPEATS="5",NBC_REPEATS="10")
        log=path.with_suffix(".log")
        with log.open("w") as out:
            out.write(f"V30 exact script_sha256={sha(script)}\n");out.flush()
            cmd=[sys.executable,"-c","import os,runpy,sys,tempfile; tempfile.tempdir=os.getcwd(); "
                 "runpy.run_path(sys.argv[1],run_name='__main__')",str(script)]
            job=subprocess.run(cmd,cwd=folder,env=env,stdout=out,stderr=subprocess.STDOUT)
        if job.returncode:
            lines=log.read_text(errors="replace").splitlines()
            raise RuntimeError(f"V30 nested worker failed: {lines[-1] if lines else job.returncode}\nSee {log}")
        f=reader.read_capture(folder/CAPTURE,query)
        ref=pd.read_csv(folder/"submission.csv",dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
        if not ref.index.is_unique or set(ref.index)!=set(query): raise ValueError("V30 worker output IDs differ")
        reader.verify(f,ref.loc[query])
        tmp=path.with_suffix(".tmp");tmp.write_bytes((folder/CAPTURE).read_bytes());tmp.replace(path)
        mtmp=meta.with_suffix(".tmpjson");mtmp.write_text(json.dumps({**expected,"sha256":sha(path)}));mtmp.replace(meta)
    print(f"V30 exact fit {len(fit)} -> {len(query)} in {perf_counter()-start:.1f}s",flush=True)
    return f,False,sha(path)


def inner(engine,root,source,bundle,y,cache,signature,reader,runtime,allow_fit=True,label=""):
    frames=[];hashes={}
    for k,(a,v) in enumerate(runtime.inner_splits(y),1):
        print("inner",label,k,"starting",flush=True)
        f,hit,h=capture(engine,root,source,bundle,a,v,y.index,cache,signature,reader,allow_fit)
        frames.append(f);hashes[str(k)]=h
        print("inner",label,k,"cache" if hit else "fit","done",flush=True)
    return frames,hashes

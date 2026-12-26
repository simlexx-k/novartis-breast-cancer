"""Private trial-proxy replay directories; cached, separate screening/true refits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from .instrument import CAPTURE,fold_source,screening_source,digest
from .runtime import ID,FIELDS,read_capture,verify
from v23.__main__ import key_of

SHARED=("V1_Exact_C3","C3_DiscreteHaz")


def write_fold(engine,folder,root,fit,query):
    if not fit.is_unique or not query.is_unique or len(fit.intersection(query)):
        raise ValueError("Overlapping or duplicate patients")
    def read(path):
        return pd.read_csv(path,dtype=str,keep_default_na=False)
    p=read(root/"train.csv").set_index(ID)
    if (not p.index.is_unique or set(p.index)!=set(fit).union(query)
            or not pd.to_numeric(p.STUDYTYPE,errors="raise").eq(2).all()):
        raise ValueError("Invalid registry source IDs")
    for name,ids in (("train",fit),("test",query)):
        (folder/name).mkdir()
        t=p.loc[ids].copy()
        if name=="test":
            t=t.drop(columns=engine.TARGETS)
            # Only change the routing code in the unlabeled proxy query.
            t["STUDYTYPE"]="1"
        t.to_csv(folder/f"{name}.csv",index_label=ID)
    pd.DataFrame({ID:query,"prediction":0.}).to_csv(folder/"sample_submission.csv",index=False)
    for name in (*engine.VISITS,*engine.HISTORY):
        t=read(root/"train"/f"{name}.csv")
        if not t[ID].isin(p.index).all() or set(engine.TARGETS).intersection(t):
            raise ValueError("Invalid side table")
        for split,ids in (("train",fit),("test",query)):
            t.loc[t[ID].isin(ids)].to_csv(folder/split/f"{name}.csv",index=False)


def capture_path(cache,signature,fit,query,kind):
    key=key_of(dict(signature=signature,fit=fit.tolist(),query=query.tolist(),kind=kind))
    return cache/kind/f"{key}.csv"


def proxy_replay(engine,root,source,bundle,fit,query,cache,signature,kind,shared=None):
    if kind not in ("screen","exact"):
        raise ValueError("Unknown replay type")
    if kind=="screen" and (shared is None or not shared.index.equals(query) or list(shared)!=list(SHARED)):
        raise ValueError("Screen requires matched V19 shared terms")
    path=capture_path(cache,signature,fit,query,kind)
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    if path.is_file():
        return read_capture(path,query),True
    log=path.with_suffix(".log")
    with tempfile.TemporaryDirectory(prefix="v24_proxy_") as tmp:
        folder=Path(tmp)
        write_fold(engine,folder,root,fit,query)
        # Expose the already verified extracted package and checkpoint to the
        # original PFN loader. No unverified alternate zip or package search.
        local_bundle=folder/"pfn_bundle"
        local_bundle.mkdir()
        for name in ("survivalpfn_v0.1.pt","survivalpfn-inference"):
            (local_bundle/name).symlink_to((bundle/name).resolve())
        if kind=="screen":
            shared.to_csv(folder/"v24_shared.csv",index_label=ID)
            code=screening_source(source)
        else:
            code=fold_source(source)
        script=folder/"reference.py"
        script.write_text(code)
        env=os.environ.copy()
        env.update(NBC_DATA=str(folder),TMPDIR=str(folder),NOVARTIS_PFN_PATH=str(local_bundle),
                   NOVARTIS_PFN_RUNTIME=str(folder),V13_V1_REPEATS="10",V13_DH_REPEATS="5",
                   NBC_REPEATS="10")
        # Keep exact input- and script-digests in the private worker log.
        with log.open("w") as out:
            out.write(f"V24 {kind} script_sha256={digest(code)}\n")
            out.flush()
            command=[sys.executable,"-c",
                    "import os,runpy,sys,tempfile; tempfile.tempdir=os.getcwd(); "
                    "runpy.run_path(sys.argv[1],run_name='__main__')",str(script)]
            job=subprocess.run(command,cwd=folder,env=env,stdout=out,stderr=subprocess.STDOUT)
        if job.returncode:
            lines=log.read_text(errors="replace").splitlines()
            raise RuntimeError(f"V24 {kind} replay failed: {lines[-1] if lines else job.returncode}\nSee {log}")
        frame=read_capture(folder/CAPTURE,query)
        ref=pd.read_csv(folder/"submission.csv",dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
        if not ref.index.is_unique or set(ref.index)!=set(query):
            raise ValueError("Replay submission IDs mismatch")
        verify(frame,ref.loc[query])
        temp=path.with_suffix(".tmp")
        # Copy exact worker CSV bytes so the reference parity survives reload.
        temp.write_bytes((folder/CAPTURE).read_bytes())
        temp.replace(path)
    return frame,False

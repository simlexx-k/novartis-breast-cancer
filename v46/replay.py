"""Isolated registry replays, strict cache receipts, and component parity."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

import features
from v20 import search
from v20.inference import check_scores
from v45 import __main__ as prior
from . import instrument

ID=features.ID
REPO=Path(__file__).resolve().parent.parent


def key_of(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def atomic_json(path,value):
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)


def validate_partition(p,fit,query):
    if (not fit.is_unique or not query.is_unique or fit.hasnans or query.hasnans or not len(fit) or not len(query)
            or len(fit.intersection(query)) or set(fit).union(query)!=set(p.index)):
        raise ValueError('Invalid held-out registry partition')
    if p.loc[fit,'PROGRESS'].value_counts().reindex([0,1],fill_value=0).min()<5:
        raise ValueError('Insufficient source events or censoring for five-fold reference')


def write_fold(folder,root,fit,query):
    """Only the source train tables are read; query labels never reach either worker."""
    def read(path): return pd.read_csv(path,dtype=str,keep_default_na=False)
    p=read(root/'train.csv').set_index(ID)
    if (not p.index.is_unique or p.index.hasnans or not pd.to_numeric(p.STUDYTYPE).eq(2).all()):
        raise ValueError('Expected actual registry source')
    validate_partition(p.assign(PROGRESS=pd.to_numeric(p.PROGRESS)),fit,query)
    for name,ids in [('train',fit),('test',query)]:
        (folder/name).mkdir()
        data=p.loc[ids].copy()
        if name=='test': data=data.drop(columns=features.TARGETS)
        data.to_csv(folder/f'{name}.csv',index_label=ID)
    pd.DataFrame({ID:query,'prediction':0.}).to_csv(folder/'sample_submission.csv',index=False)
    for name in (*features.VISITS,*features.HISTORY):
        t=read(root/'train'/f'{name}.csv')
        if not t[ID].isin(p.index).all() or set(features.TARGETS+['STUDYTYPE']).intersection(t.columns):
            raise ValueError('Invalid source side-table schema: '+name)
        for split,ids in [('train',fit),('test',query)]:
            t.loc[t[ID].isin(ids)].to_csv(folder/split/f'{name}.csv',index=False)


def check_terms(frame,ids,weights):
    if not frame.index.equals(ids) or list(frame)!=[*weights,'reference']:
        raise ValueError('Unexpected reference terms/IDs')
    check_scores(frame)
    reconstructed=pd.Series(sum(w*frame[k].rank(pct=True).to_numpy() for k,w in weights.items()),index=ids).rank(pct=True)
    if not np.allclose(reconstructed,frame.reference,rtol=0,atol=1e-12):
        raise ValueError('V13 registry reference reconstruction failed')
    return frame


def read_scores(path,ids,columns):
    f=pd.read_csv(path,dtype={ID:str},converters={k:float for k in columns}).set_index(ID)
    if not f.index.is_unique or set(f.index)!=set(ids) or list(f)!=list(columns):
        raise ValueError('Unexpected cache/output IDs or columns: '+str(path))
    check_scores(f)
    return f.loc[ids]


def read_reference_output(folder,query,weights):
    t=read_scores(folder/'v20_terms.csv',query,weights)
    ref=read_scores(folder/'submission.csv',query,['prediction']).prediction
    t['reference']=ref
    return check_terms(t,query,weights)


def run_child(command,folder,log,env,marker):
    with log.open('w') as out:
        out.write(marker+'\n');out.flush()
        proc=subprocess.run(command,cwd=folder,env=env,stdout=out,stderr=subprocess.STDOUT)
    if proc.returncode:
        lines=log.read_text(errors='replace').splitlines()
        raise RuntimeError(f'V46 worker failed: {lines[-1] if lines else proc.returncode}\nSee {log}')


class Cache:
    def __init__(self,path,signature):
        self.path,self.signature=path,signature
        path.mkdir(parents=True,exist_ok=True,mode=0o700)

    def paths(self,kind,meta):
        key=key_of(dict(signature=self.signature,kind=kind,**meta))
        path=self.path/kind/(key+'.csv')
        path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        return path,path.with_suffix('.receipt.json'),key

    def load(self,kind,meta,ids,columns,validate=lambda x:x):
        path,receipt,key=self.paths(kind,meta)
        if not path.exists() and not receipt.exists(): return None
        if not path.is_file() or not receipt.is_file():
            raise ValueError('Incomplete V46 cache pair; inspect/remove only these entries: '+str(path))
        expected=dict(signature=self.signature,key=key,sha256=search.digest(path))
        if json.loads(receipt.read_text())!=expected:
            raise ValueError('Changed V46 cache entry: '+str(path))
        return validate(read_scores(path,ids,columns))

    def save(self,kind,meta,frame):
        path,receipt,key=self.paths(kind,meta)
        if path.exists() or receipt.exists(): raise ValueError('Concurrent or unexpected cache write: '+str(path))
        check_scores(frame)
        temp=path.with_suffix(f'.{os.getpid()}.tmp')
        frame.to_csv(temp,index_label=ID)
        reloaded=read_scores(temp,frame.index,list(frame))
        if not np.array_equal(frame.to_numpy(float),reloaded.to_numpy(float)):
            temp.unlink(missing_ok=True)
            raise ValueError('V46 score serialization changed values')
        temp.replace(path)
        atomic_json(receipt,dict(signature=self.signature,key=key,sha256=search.digest(path)))
        return reloaded


class Replayer:
    def __init__(self,root,source,weights,cache):
        self.root,self.source,self.weights,self.cache=root,source,weights,cache
        self.scripts={d:instrument.worker(source,d) for d in (None,'surveys=0','surveys=1')}

    def predict(self,fit,query,seed,domain=None):
        code=self.scripts.get(domain,self.scripts[None])
        meta=dict(fit=fit.tolist(),query=query.tolist(),domain=domain,worker_sha=instrument.digest(code))
        rmeta=dict(fit=fit.tolist(),query=query.tolist(),domain=domain,seed=seed)
        check=lambda f:check_terms(f,query,self.weights)
        reference=self.cache.load('reference',meta,query,[*self.weights,'reference'],check)
        registry=self.cache.load('registry',rmeta,query,['registry'])
        ref_hit,reg_hit=reference is not None,registry is not None
        if not (ref_hit and reg_hit):
            with tempfile.TemporaryDirectory(prefix='v46_registry_') as tmp:
                folder=Path(tmp)
                write_fold(folder,self.root,fit,query)
                env=os.environ.copy()
                env.update(NBC_DATA=str(folder),TMPDIR=str(folder),V13_V1_REPEATS='10',V13_DH_REPEATS='5',NBC_REPEATS='10',
                           PYTHONDONTWRITEBYTECODE='1')
                env.pop('NBC_OUT',None)
                if not ref_hit:
                    script=folder/'reference.py';script.write_text(code)
                    log=self.cache.paths('reference',meta)[0].with_suffix('.log')
                    print('V46 reference fit starting',log,flush=True)
                    run_child([sys.executable,'-c','import os,runpy,sys,tempfile; tempfile.tempdir=os.getcwd(); runpy.run_path(sys.argv[1],run_name="__main__")',str(script)],folder,log,env,'V46 reference '+instrument.digest(code))
                    lines=log.read_text(errors='replace').splitlines()
                    if sum(line.startswith('V46 compact source-unsupported columns:') for line in lines)!=1:
                        raise ValueError('Compact source-schema adapter did not execute exactly once')
                    if domain in ('surveys=0','surveys=1'):
                        marker='V46 survey-free hazard query as NaN:' if domain=='surveys=0' else 'V46 DK source-absent survey columns:'
                        if sum(line.startswith(marker) for line in lines)!=1:
                            raise ValueError('Expected survey-domain adapter did not execute')
                    reference=self.cache.save('reference',meta,read_reference_output(folder,query,self.weights))
                if not reg_hit:
                    (folder/'pinned_reference.py').write_text(self.source)
                    log=self.cache.paths('registry',rmeta)[0].with_suffix('.log')
                    print('V46 V18A fixed correction starting',log,flush=True)
                    run_child([sys.executable,str(REPO/'v46'/'registry_worker.py'),str(seed)],folder,log,env,'V46 V18A fixed seed '+str(seed))
                    registry=self.cache.save('registry',rmeta,read_scores(folder/'registry.csv',query,['registry']))
        f=check(reference).add_prefix('only_').rename(columns={'only_reference':'reference'})
        f['registry']=registry.registry
        # V19's previously frozen 30% overlay is a diagnostic, not selectable.
        f['blend_30']=70*f.reference.rank(pct=True)/100+30*f.registry.rank(pct=True)/100
        return f,dict(reference_cache=ref_hit,registry_cache=reg_hit,
                        reference_sha256=search.digest(self.cache.paths('reference',meta)[0]),
                        registry_sha256=search.digest(self.cache.paths('registry',rmeta)[0]))

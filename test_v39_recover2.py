"""Regression tests for the reverse-survey DK source-schema repair."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import v39_recover2 as r
import v39_recover as first
from v39 import __main__ as base
from v24.replay import capture_path

STUB='''def run(dk,A_dk_tr,A_dk_te):
    dk_ms = dk.members()
    for m in dk_ms.values():
        m.fit(A_dk_tr,None,None)
    return dk_ms, {k:m.predict(A_dk_te) for k,m in dk_ms.items()}
'''

class Cox2:
    def __init__(self,cols): self.cols=cols
    def fit(self,X,T,E): self.med=X[self.cols].median();return self
    def predict(self,X): return X[self.cols].fillna(self.med).sum(axis=1)

class ETMartImputed(Cox2): pass

class Pct:
    def __init__(self,inner): self.inner=inner
    def fit(self,X,T,E): self.inner.fit(X,T,E);return self
    def predict(self,X): return self.inner.predict(X)


def fixture():
    cols=["x",*r.ABSENT,"y"]
    dk=SimpleNamespace(DK=cols,members=lambda:{"dk_cox":Pct(Cox2(cols)),"dk_et":Pct(ETMartImputed(cols))})
    train=pd.DataFrame(dict(x=[1.,2.],y=[3.,4.]))
    query=pd.DataFrame(dict(x=[5.,6.],y=[7.,8.]))
    return dk,train,query

class Recovery2Tests(unittest.TestCase):
    def test_repair_training_and_prediction(self):
        dk,train,query=fixture()
        cl=list(dk.DK);tr=train.copy();te=query.copy()
        env={};exec(STUB,env)
        with self.assertRaises(KeyError):env['run'](dk,train,query)
        env={};exec(r.align_worker(STUB),env)
        members,results=env['run'](dk,train,query)
        self.assertEqual(dk.DK,cl)
        for k,m in members.items():
            self.assertEqual(m.inner.cols,["x","y"])
            np.testing.assert_array_equal(results[k],[12.,14.])
        pd.testing.assert_frame_equal(train,tr);pd.testing.assert_frame_equal(query,te)

    def test_fail_closed(self):
        dk,train,query=fixture();env={};exec(r.align_worker(STUB),env)
        with self.assertRaisesRegex(ValueError,"layout"):
            env['run'](dk,train,query.assign(unexpected=1.))
        with self.assertRaisesRegex(ValueError,"source columns"):
            env['run'](dk,train.drop(columns='x'),query.drop(columns='x'))
        with self.assertRaisesRegex(ValueError,"source columns"):
            env['run'](dk,train.assign(qs_SCORE1_bl=0.),query.assign(qs_SCORE1_bl=1.))
        dk.members=lambda:{"other":Pct(Cox2(dk.DK))}
        with self.assertRaisesRegex(ValueError,"members"):
            env['run'](dk,train,query)
        for bad in (STUB+STUB,STUB.replace(r.DK_MARKER,"    dk_ms = {}")):
            with self.assertRaises(ValueError):r.align_worker(bad)

    def test_dispatch(self):
        original,previous=Mock(),Mock()
        a,v=pd.Index(['a']),pd.Index(['v'])
        runner=r.Recovery(original,previous,a,v,"code",Path('cache'),"sig")
        with patch.object(r,'repaired_replay',return_value='new') as m:
            self.assertEqual(runner.exact(a,v),'new')
            m.assert_called_once_with(original,a,v,'code',Path('cache'),'sig')
            runner.exact(v,a);previous.exact.assert_called_once_with(v,a)
            runner.kernel(a,v);original.kernel.assert_called_once_with(a,v)

    def test_previous_cache_required(self):
        a,v=pd.Index(['a']),pd.Index(['v'])
        with tempfile.TemporaryDirectory() as d:
            cache=Path(d);original=SimpleNamespace(cache=cache/'old',signature='base')
            e=capture_path(cache,r.FIRST_SIGNATURE,a,v,'exact')
            k=original.cache/'kernel'/(base.cache_key('base',a,v)+'.csv')
            with self.assertRaisesRegex(ValueError,'refit'):
                r.require_first_cache(original,a,v,cache,'worker')
            for f in (e,k):
                f.parent.mkdir(parents=True,exist_ok=True);f.write_text('test')
                f.with_suffix('.receipt.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'invalid'):
                r.require_first_cache(original,a,v,cache,'worker')
            base.atomic_json(e.with_suffix('.receipt.json'),dict(signature=r.FIRST_SIGNATURE,sha256=base.search.digest(e),worker_sha=r.digest('worker'),domain=first.DOMAIN))
            with patch.object(r,'read_capture') as read:
                r.require_first_cache(original,a,v,cache,'worker');read.assert_called_once_with(e,v)
            self.assertEqual(e.read_text(),'test')

    def test_survey_source_check(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);(folder/'train').mkdir()
            engine=SimpleNamespace(VISITS={'QS1':('QSDAY',[]),'QS2':('QSDAY',[])})
            for k in engine.VISITS:
                (folder/'train'/f'{k}.csv').write_text('USUBJID,QSDAY\na,\n')
            r.validate_survey_free_source(folder,engine)
            (folder/'train'/'QS1.csv').write_text('USUBJID,QSDAY\na,0\n')
            with self.assertRaisesRegex(ValueError,'observed'):
                r.validate_survey_free_source(folder,engine)

    def test_first_implementation_unchanged(self):
        self.assertEqual(base.search.digest(Path(first.__file__)),r.FIRST_IMPLEMENTATION_SHA)

if __name__=='__main__':unittest.main()

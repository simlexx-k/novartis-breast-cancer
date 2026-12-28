"""Data isolation, exact likelihood math and end-to-end protocol tests."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from . import data, model
from . import __main__ as run


def fixture(root,n=100):
    rng=np.random.default_rng(4747)
    ids=[f'p{i:03}' for i in range(n)]
    latent=rng.normal(size=n)
    t=rng.exponential(430*np.exp(-latent*.6))
    c=rng.exponential(900,size=n)
    p=pd.DataFrame({data.ID:ids,'STUDYTYPE':2,'THERAPY2':np.arange(n)%2,
                    'PROGRESSDAY':99+np.maximum(np.minimum(t,c),1),'PROGRESS':(t<=c).astype(int),
                    'STAGEINITDAY':-rng.integers(1,1000,n)})
    for col in data.STATIC:
        p[col]=rng.integers(1,4,n)
    p.to_csv(root/'train.csv',index=False)
    (root/'train').mkdir()
    for table,(day,fields) in data.TABLES.items():
        rows=[]
        for j,ident in enumerate(ids):
            # Nonoverlapping challenges to monitoring and questionnaire availability.
            if table.startswith('QS') and j%3==0:
                continue
            days=[0,35,90] if j%4<2 else [0]
            for d in days:
                row={data.ID:ident,day:d}
                for k,col in enumerate(fields):
                    row[col]=10+k+latent[j]+.02*d*latent[j]+rng.normal(scale=.2)
                rows.append(row)
        pd.DataFrame(rows,columns=[data.ID,day,*fields]).to_csv(root/'train'/f'{table}.csv',index=False)
    # A deliberately invalid test file must never be opened.
    (root/'test.csv').write_text('not permitted to use\n')
    return p


class Tests(unittest.TestCase):
    def test_exact_exposure_and_event_boundary(self):
        time=np.array([45.,90.,91.,2500.])
        exposure=model.exposure(time)*365
        np.testing.assert_allclose(exposure[0],[45,0,0,0,0,0,0])
        np.testing.assert_allclose(exposure[1],[90,0,0,0,0,0,0])
        np.testing.assert_allclose(exposure[2],[90,1,0,0,0,0,0])
        np.testing.assert_allclose(exposure.sum(1),time)
        ev=model.event_matrix(time,[1,1,0,1])
        self.assertEqual(ev[1,0],1)
        self.assertEqual(ev[2].sum(),0)
        self.assertEqual(ev[-1,-1],1)
        self.assertEqual(exposure[2].sum(),91)

    def test_analytic_gradient(self):
        rng=np.random.default_rng(44)
        x=rng.normal(size=(18,4))
        time=rng.uniform(1,2000,size=18)
        ex=model.exposure(time); ev=model.event_matrix(time,rng.integers(0,2,18))
        for varying in (False,True):
            theta=rng.normal(size=7+4*(2 if varying else 1))*.15
            args=(x,ex,ev,varying,-.2)
            error=check_grad(lambda z:model.objective(z,*args)[0],
                             lambda z:model.objective(z,*args)[1],theta)
            self.assertLess(error,1e-6)

    def test_fit_monotonic_and_finite(self):
        rng=np.random.default_rng(744)
        x=pd.DataFrame(rng.normal(size=(250,4)))
        t=rng.exponential(400*np.exp(-x[0]))
        censor=rng.exponential(1200,size=len(t))
        with threadpool_limits(limits=1):
            for varying in (False,True):
                m=model.Survival(varying).fit(x,np.minimum(t,censor),t<=censor)
                a=m.predict(x)
                self.assertTrue(np.isfinite(a.to_numpy()).all())
                self.assertTrue(a.risk_180.le(a.risk_365).all() and a.risk_365.le(a.risk_730).all())
                self.assertGreater(a.risk.corr(x[0]),.65)

    def test_training_only_neutrality_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root); c=data.load_source(root)
            a=c.patients.index[:80]; q=c.patients.index[80:]
            rep=data.Representation().fit(c,a)
            saved=rep.transform(c,a)
            # Change held-out outcomes and observations, including known code
            # support; no source representation or predictions may change.
            c.patients.loc[q,'PROGRESS']=1-c.patients.loc[q,'PROGRESS']
            c.patients.loc[q,'AGEGROUP']=999
            for records in c.channels.values():
                for i in q:
                    records[i]=(np.array([99.]),np.array([1e6]))
            rep2=data.Representation().fit(c,a)
            after=rep2.transform(c,a)
            for k in saved:
                pd.testing.assert_frame_equal(saved[k],after[k])
            query=rep2.transform(c,q)
            self.assertTrue(query['static'].filter(regex='AGEGROUP=').eq(0).all().all())
            # Missing measurements yield prior/zero deviations, not a learned
            # outcome-dependent query imputation.
            for records in c.channels.values():
                for i in q:
                    records.pop(i,None)
            f=rep2.transform(c,q)['functional'].filter(regex=':')
            self.assertGreater(f.shape[1],0)
            self.assertTrue(f.eq(0).all().all())
            # Single observation cannot imply changing individual slope.
            channel=next(iter(rep2.channels.values()))
            _,coef=channel.predict(np.array([99.]),np.array([20.]))
            np.testing.assert_array_equal(coef[1:],np.zeros(2))

    def test_future_rejected_duplicates_collapsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root)
            path=root/'train/VS.csv'
            f=pd.read_csv(path)
            f=pd.concat([f,f.iloc[:1]],ignore_index=True)
            f.to_csv(path,index=False)
            c=data.load_source(root)
            t,_=c.channels['VS:HRTRATE']['p000']
            self.assertEqual(len(t),3)
            f.loc[0,'VSTESTDAY']=100
            f.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'Post-landmark'):
                data.load_source(root)

    def test_complete_run_no_test_or_incumbent_inputs(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp)/'raw'; root.mkdir(); fixture(root)
            dest=Path(tmp)/'full'
            d=run.run(argparse.Namespace(root=root,dest=dest,mode='full',draws=20,benchmark=None))
            self.assertTrue(d['checks']['full_grid'])
            self.assertFalse(d['submission_ready'])
            self.assertFalse(d['promote'])
            self.assertFalse(d['checks']['conditional_intervals'])
            self.assertEqual(d['folds'],20)
            self.assertEqual(d['domain_holdouts'],6)
            oof=pd.read_csv(dest/'oof.csv')
            self.assertEqual(len(oof),400)
            self.assertFalse(oof.duplicated(['split','seed',data.ID]).any())
            self.assertTrue(oof[model.PRIMARY].between(0,1).all())
            m=json.loads((dest/'manifest.json').read_text())
            self.assertNotIn('test.csv',m['source_files'])
            self.assertEqual(m['output_sha256']['oof.csv'],run.sha(dest/'oof.csv'))
            self.assertEqual(len(pd.read_csv(dest/'paired.csv')),6)
            # Match synthetic incumbent reports by keys, partition counts and
            # source hashes, never use them as input to a fit.
            old=Path(tmp)/'old';old.mkdir()
            for name in ('folds.csv','domain_holdouts.csv'):
                pd.read_csv(dest/name).assign(v27_registry=.6,v45_primary=.61).to_csv(old/name,index=False)
            core=dict(protocol='v46_fresh_registry_shrinkage_v1',seeds=run.SEEDS,
                      train_files=m['source_files'])
            signature=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            (old/'manifest.json').write_text(json.dumps(dict(core=core,signature=signature,mode='full',
                output_sha256={k:run.sha(old/k) for k in ('folds.csv','domain_holdouts.csv')})))
            f=pd.read_csv(dest/'folds.csv'); h=pd.read_csv(dest/'domain_holdouts.csv')
            comp=run.benchmark(old,root,f,h)
            self.assertEqual(len(comp),26)
            np.testing.assert_allclose(comp.gain_over_v27_registry,comp[model.PRIMARY]-.6)
            self.assertEqual(set(comp.scope),{'fold','domain'})
            (old/'folds.csv').write_text('tampered')
            with self.assertRaises(ValueError):
                run.benchmark(old,root,f,h)

    def test_pair_ties(self):
        y=pd.DataFrame(dict(PROGRESSDAY=[100.,100.,200.],PROGRESS=[1,0,1]))
        i,j=run.pairs(y)
        self.assertEqual(set(zip(i,j)),{(0,1),(0,2)})
        np.testing.assert_array_equal(run.credit(np.array([[.5],[.5],[.4]]),i,j),[[.5],[1.]])


if __name__=='__main__':
    unittest.main()

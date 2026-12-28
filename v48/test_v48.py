"""Synthetic raw data, risk-set statistics, honesty and complete reporting tests."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import data,forest
from . import __main__ as run


def fixture(root,n=150,extra=20):
    rng=np.random.default_rng(4848)
    ids=[f'p{i:04}' for i in range(n)]
    risk=rng.normal(size=n)
    t=rng.exponential(420*np.exp(-risk*.5))
    censor=rng.exponential(900,size=n)
    # Outcome-independent synthetic features; no competition data.
    p=pd.DataFrame({data.ID:ids,'STUDYTYPE':2,'THERAPY2':np.arange(n)%2,
                    'PROGRESSDAY':99+np.maximum(np.minimum(t,censor),1),'PROGRESS':(t<=censor).astype(int),
                    'STAGEINITDAY':-rng.integers(1,1000,n),'SAECOUNT':rng.poisson(2,n),
                    'AEACNRIB':rng.integers(1,4,n),'ETHNIC':rng.integers(1,4,n),'UNREVIEWED':risk})
    for col in data.CLINICAL:
        p[col]=rng.integers(1,4,n)
    for j in range(extra):
        p[f'SAESOC_{j}']=rng.poisson(.3,n)
    p.to_csv(root/'train.csv',index=False)
    (root/'train').mkdir()
    for name,(day,fields) in data.VISITS.items():
        rows=[]
        for j,ident in enumerate(ids):
            if name.startswith('QS') and j%3==0:
                continue
            for d in ([0,40,90] if j%4<2 else [0]):
                rows.append({data.ID:ident,day:d,**{c:10+k+risk[j]+rng.normal() for k,c in enumerate(fields)}})
        pd.DataFrame(rows,columns=[data.ID,day,*fields]).to_csv(root/'train'/f'{name}.csv',index=False)
    for name,(start,end,codes) in data.HISTORY.items():
        rows=[]
        for j,ident in enumerate(ids):
            for k in range(j%4):
                row={data.ID:ident,start:-200+30*k+j%7,**{c:(j+k)%3+1 for c in codes}}
                if end: row[end]=row[start]+30
                rows.append(row)
        pd.DataFrame(rows,columns=[data.ID,start,*([end] if end else []),*codes]).to_csv(root/'train'/f'{name}.csv',index=False)
    (root/'test.csv').write_text('Must not read competition test\n')
    return p


class Tests(unittest.TestCase):
    def test_tied_logrank_matches_direct_risk_sets(self):
        t=np.array([1.,1.,2.,3.,3.,4.,5.]);e=np.array([1,0,1,1,1,0,1])
        masks=np.column_stack(([1,1,1,0,0,1,0],[0,1,0,1,0,1,1],np.zeros(len(t)))).astype(bool)
        results=[]
        for left in masks.T:
            u=var=0.
            for day in np.unique(t[e==1]):
                risk=t>=day;event=(t==day)&(e==1)
                y=int(risk.sum());d=int(event.sum())
                if y<=1: continue
                prop=(risk&left).sum()/y
                u+=(event&left).sum()-d*prop
                var+=d*prop*(1-prop)*(y-d)/(y-1)
            results.append(u*u/var if var>0 else 0.)
        np.testing.assert_allclose(forest.logrank_scores(t,e,masks),results,rtol=0,atol=1e-12)
        np.testing.assert_allclose(forest.logrank_scores(t,e,~masks),results,rtol=0,atol=1e-12)

    def test_exact_leaf_rmst_and_censoring(self):
        out=forest.curve_summary([90,180],[1,0])
        s=np.exp(-.5)
        expected=1-(90+(forest.HORIZON-90)*s)/forest.HORIZON
        np.testing.assert_allclose(out,[expected,1-s,1-s,1-s],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(forest.curve_summary([90,180],[0,0]),np.zeros(4))
        np.testing.assert_array_equal(forest.curve_summary([1500,2000],[1,1]),np.zeros(4))

    def test_honest_partition_and_shape(self):
        rng=np.random.default_rng(49)
        x=rng.normal(size=(150,5));t=rng.exponential(400*np.exp(-x[:,0]))
        cen=rng.exponential(800,size=len(x));e=(t<=cen).astype(int);t=np.minimum(t,cen)
        def shape(tree):
            return (tree.feature,tree.threshold,shape(tree.left),shape(tree.right)) if tree.feature>=0 else (-1,)
        for a,b,seed in forest.honest_partitions(len(t),123,3):
            self.assertEqual(len(np.intersect1d(a,b)),0)
            first=forest.grow(x,t,e,a,np.random.default_rng(seed))
            changed=e.copy();changed[b]=1-changed[b]
            second=forest.grow(x,t,changed,a,np.random.default_rng(seed))
            self.assertEqual(shape(first),shape(second))
        f=pd.DataFrame(x)
        first=forest.Forest(1,8).fit(f,t,e).predict(f)
        second=forest.Forest(1,8).fit(f,t,e).predict(f)
        pd.testing.assert_frame_equal(first,second,check_exact=True)
        self.assertTrue(first.risk.between(0,1).all())
        self.assertTrue(first.risk_180.le(first.risk_365).all() and first.risk_365.le(first.risk_730).all())

    def test_source_only_categories_and_data_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);c=data.load_source(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            enc=data.Encoder().fit(c,a)
            before=enc.transform(c,a)
            c.nominal['clinical'].loc[b,'AGEGROUP']=999
            for records in c.history_codes.values():
                for ident in b:records[ident]={999.:100}
            c.patients.loc[b,'PROGRESS']=1-c.patients.loc[b,'PROGRESS']
            enc2=data.Encoder().fit(c,a)
            after=enc2.transform(c,a)
            for name in before: pd.testing.assert_frame_equal(before[name],after[name])
            query=enc2.transform(c,b)
            self.assertTrue(len(query['clinical'].columns)<len(query['broad'].columns)<len(query['full'].columns))
            self.assertFalse(any('999' in col for col in query['full']))
            self.assertFalse({'STUDYTYPE','ETHNIC','UNREVIEWED',*data.TARGETS}.intersection(query['full']))
            self.assertTrue(np.isfinite(query['full'].to_numpy()).all())

    def test_future_side_table_rejected(self):
        for table,day in [('VS','VSTESTDAY'),('PriorMED','PTMEDENDDAY')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);fixture(root)
                path=root/'train'/f'{table}.csv'
                f=pd.read_csv(path);f.loc[0,day]=100;f.to_csv(path,index=False)
                with self.assertRaisesRegex(ValueError,'Post-landmark'):
                    data.load_source(root)

    def test_end_to_end_full_and_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp)/'raw';root.mkdir();fixture(root)
            dest=Path(tmp)/'full'
            decision=run.run(argparse.Namespace(root=root,dest=dest,mode='full',draws=20,benchmark=None,v47=None),n_trees=3)
            self.assertTrue(decision['checks']['full_grid'])
            self.assertFalse(decision['submission_ready'])
            self.assertFalse(decision['next_stage'])
            self.assertEqual(decision['folds'],20);self.assertEqual(decision['domain_holdouts'],6)
            f=pd.read_csv(dest/'oof.csv')
            self.assertEqual(len(f),600)
            self.assertFalse(f.duplicated(['split','seed',data.ID]).any())
            self.assertTrue(f[forest.PRIMARY].between(0,1).all())
            m=json.loads((dest/'manifest.json').read_text())
            self.assertNotIn('test.csv',m['source_files'])
            self.assertEqual(m['output_sha256']['feature_audit.json'],run.sha(dest/'feature_audit.json'))
            folds=pd.read_csv(dest/'folds.csv');holdouts=pd.read_csv(dest/'domain_holdouts.csv')
            old=Path(tmp)/'v46';old.mkdir()
            for frame,name in [(folds,'folds.csv'),(holdouts,'domain_holdouts.csv')]:
                frame.assign(v27_registry=.6,v45_primary=.61).to_csv(old/name,index=False)
            core=dict(protocol='v46_fresh_registry_shrinkage_v1',seeds=run.SEEDS,train_files=m['source_files'])
            signature=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            m46=dict(core=core,signature=signature,mode='full',output_sha256={k:run.sha(old/k) for k in ('folds.csv','domain_holdouts.csv')})
            (old/'manifest.json').write_text(json.dumps(m46))
            compared=run.compare_benchmark(old,root,folds,holdouts,'v46')
            self.assertEqual(len(compared),26)
            np.testing.assert_allclose(compared.gain_over_v46_registry,compared[forest.PRIMARY]-.61)
            v47=Path(tmp)/'v47';v47.mkdir()
            for frame,name in [(folds,'folds.csv'),(holdouts,'domain_holdouts.csv')]:
                frame.assign(functional_tv=.59).to_csv(v47/name,index=False)
            (v47/'manifest.json').write_text(json.dumps(dict(protocol='v47_independent_functional_piecewise_exponential_v1',
                mode='full',seeds=run.SEEDS,source_files=m['source_files'],
                output_sha256={k:run.sha(v47/k) for k in ('folds.csv','domain_holdouts.csv')})))
            df=run.compare_benchmark(v47,root,folds,holdouts,'v47')
            np.testing.assert_allclose(df.gain_over_v47_functional_tv,df[forest.PRIMARY]-.59)
            (old/'folds.csv').write_text('tampered')
            with self.assertRaises(ValueError):run.compare_benchmark(old,root,folds,holdouts,'v46')


if __name__=='__main__':
    unittest.main()

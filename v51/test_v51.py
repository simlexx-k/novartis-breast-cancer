"""Synthetic verification for nested direct survival ranking."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits
from v48 import data
from v48.test_v48 import fixture
from v49 import metric
from v50 import model as v50
from . import model
from . import __main__ as run


class Tests(unittest.TestCase):
    def test_unsorted_pairs_and_gradient(self):
        t=np.array([500.,20.,20.,120.,1500.,115.,220.,240.])
        e=np.array([0,0,1,1,1,1,0,1])
        i,j,w=model.ranking_context(t,e)
        ri,rj=np.nonzero((e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0))))
        self.assertEqual(set(zip(i,j)),set(zip(ri,rj)))
        self.assertAlmostEqual(w.sum(),1.)
        rng=np.random.default_rng(51);x=rng.normal(size=(len(t),5));beta=rng.normal(size=5)
        f=lambda b:model.objective(b,x,(i,j,w),.03)
        self.assertLess(check_grad(lambda z:f(z)[0],lambda z:f(z)[1],beta),1e-6)
        learned,info=model.fit(x,(i,j,w),.03)
        self.assertTrue(info['converged'])
        self.assertLess(info['loss'],np.log(2))
        self.assertGreaterEqual(model.cindex(t,e,x@learned),0.)

    def test_landmark_and_query_invariance(self):
        rng=np.random.default_rng(51);x=rng.uniform(size=(80,4))
        d=np.abs(x[:,None,:]-x[None,:,:]).mean(2)
        a=model.anchors(d,48)
        self.assertEqual(len(set(a)),48)
        np.testing.assert_array_equal(a,model.anchors(d,48))
        source={'clinical':d,'physiology':d**2,'timing':d*.9,'codes':d*.5,'recording':d}
        query={k:v[:12].copy() for k,v in source.items()}
        v,audit=model.design(source,query)
        query2={k:x.copy() for k,x in query.items()}
        for x in query2.values():x[1:]=0.
        v2,audit2=model.design(source,query2)
        self.assertEqual(audit,audit2)
        self.assertFalse(any(r['block']=='recording' for r in audit))
        self.assertTrue(any(r['block']=='joint' for r in audit))
        for k in v:
            np.testing.assert_array_equal(v[k][0],v2[k][0])
            np.testing.assert_array_equal(v[k][1][0],v2[k][1][0])
            self.assertTrue(np.isfinite(v[k][1]).all())

    def test_nested_source_only_and_exact_global_control(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp);fixture(root);cohort=data.load_source(root)
            a,b=cohort.patients.index[:110],cohort.patients.index[110:]
            source,query,_=metric.build(cohort,a,b)
            t,e=model.labels(cohort,a)
            baseline,*_=v50.fit_views(source,query,t,e,b)
            first,info,basis,search,audit=model.fit_outer(cohort,a,b,1234)
            np.testing.assert_array_equal(first['v50_global'],baseline['rank_global'].risk.to_numpy())
            for row in search:self.assertEqual(row['fit_n']+row['target_n'],len(a))
            self.assertEqual(len(search),len(model.NEW)*len(model.PENALTIES)*model.INNER_FOLDS)
            cohort.patients.loc[b,'PROGRESS']=1-cohort.patients.loc[b,'PROGRESS']
            cohort.patients.loc[b,'PROGRESSDAY']+=800
            after,info2,basis2,search2,audit2=model.fit_outer(cohort,a,b,1234)
            self.assertEqual(search,search2)
            for k in first:np.testing.assert_array_equal(first[k],after[k])
            # Query covariate changes may affect its own score, not training or peers.
            rest=b[1:]
            for frame in (*cohort.numeric.values(),*cohort.nominal.values()):frame.loc[rest,:]=999
            for records in cohort.history_codes.values():
                for ident in rest:records[ident]={999.:100}
            after2,_,basis3,search3,_=model.fit_outer(cohort,a,b,1234)
            self.assertEqual(search,search3)
            self.assertEqual(basis,basis3)
            for k in first:np.testing.assert_allclose(first[k][0],after2[k][0],rtol=0,atol=1e-12)

    def test_grid(self):
        self.assertEqual(len(run.expected('smoke')),2)
        self.assertEqual(len(run.expected('screen')),10)
        self.assertEqual(len(run.expected('full')),30)
        self.assertFalse(set(sum((list(s) for s in run.MATCHED.values()),[])).intersection(sum((list(s) for s in run.FRESH.values()),[])))

    def test_full_report_and_matched_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp)/'raw';root.mkdir();fixture(root)
            dest=Path(tmp)/'full'
            decision=run.run(argparse.Namespace(root=root,dest=dest,mode='full',draws=20,benchmark=None,v50=None))
            self.assertEqual(decision['folds'],30);self.assertEqual(decision['domain_holdouts'],6)
            self.assertEqual(decision['matched_folds'],20);self.assertEqual(decision['fresh_folds'],10)
            self.assertTrue(decision['checks']['full_grid']);self.assertTrue(decision['checks']['nested_search'])
            self.assertFalse(decision['next_stage']);self.assertFalse(decision['submission_ready'])
            f=pd.read_csv(dest/'oof.csv')
            self.assertEqual(len(f),900);self.assertFalse(f.duplicated(['split','seed',data.ID]).any())
            self.assertTrue(np.isfinite(f[model.PRIMARY]).all())
            m=json.loads((dest/'manifest.json').read_text())
            self.assertNotIn('test.csv',m['source_files'])
            for name,digest in m['output_sha256'].items():self.assertEqual(run.sha(dest/name),digest)
            s=pd.read_csv(dest/'inner_search.csv')
            self.assertEqual(s.selected.sum(),36*len(model.NEW)*model.INNER_FOLDS)
            folds=pd.read_csv(dest/'folds.csv');holdouts=pd.read_csv(dest/'domain_holdouts.csv')
            prior=Path(tmp)/'v50';prior.mkdir()
            matched=folds.loc[folds.split.isin(run.MATCHED)]
            for frame,name in [(matched,'folds.csv'),(holdouts,'domain_holdouts.csv')]:
                frame.assign(rank_global=frame.v50_global).to_csv(prior/name,index=False)
            pm=dict(protocol='v50_independent_concordance_metric_v1',mode='full',seeds=run.MATCHED,
                    source_files=m['source_files'],output_sha256={k:run.sha(prior/k) for k in ('folds.csv','domain_holdouts.csv')})
            (prior/'manifest.json').write_text(json.dumps(pm))
            compared=run.compare_benchmark(prior,root,folds,holdouts,'v50')
            self.assertEqual(len(compared),26)
            np.testing.assert_allclose(compared.gain_over_v50_rank_global,compared[model.PRIMARY]-compared.v50_global)
            matched.assign(rank_global=.1).to_csv(prior/'folds.csv',index=False)
            with self.assertRaises(ValueError):run.compare_benchmark(prior,root,folds,holdouts,'v50')
            pm['output_sha256']['folds.csv']=run.sha(prior/'folds.csv')
            (prior/'manifest.json').write_text(json.dumps(pm))
            with self.assertRaisesRegex(ValueError,'does not reproduce'):run.compare_benchmark(prior,root,folds,holdouts,'v50')


if __name__=='__main__':unittest.main()

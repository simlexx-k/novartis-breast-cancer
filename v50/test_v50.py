"""Synthetic verification of survival derivatives, LOO ranking and matched reporting."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits
from v48.test_v48 import fixture
from v48 import data
from v49 import metric,model as old
from . import model
from . import __main__ as run


class Tests(unittest.TestCase):
    def test_weighted_rmst_and_derivative_with_ties(self):
        t=np.array([90.,90.,180.,300.,1500.]);e=np.array([1,0,1,0,1])
        ctx=model.prepare(t,e)
        w=np.array([[.15,.20,.10,.30,.25],[.25,.15,.25,.20,.15]])
        risk,grad=model.rmst_and_gradient(w,ctx)
        np.testing.assert_allclose(risk,old.curve(w,t,e)['risk'],atol=1e-12)
        for row in range(len(w)):
            def f(x):
                return model.rmst_and_gradient(x[None,:],ctx)[0][0]
            self.assertLess(check_grad(f,lambda x:model.rmst_and_gradient(x[None,:],ctx)[1][0],w[row]),1e-6)

    def test_loo_weights_and_adaptive_bandwidth(self):
        n=150;rng=np.random.default_rng(501)
        x=rng.uniform(size=(n,3))
        d=np.abs(x[:,None,:]-x[None,:,:]).mean(2)
        tau=model.local_tau(d,True)
        self.assertTrue(np.isfinite(tau).all())
        p=model.raw_probability(d,tau,True)
        w,_=model.shrink(p,True)
        self.assertTrue(np.all(np.diag(w)==0))
        np.testing.assert_allclose(w.sum(1),1.)
        ess=1/np.sum(w*w,1)
        self.assertGreaterEqual(ess.min(),30-1e-10)
        self.assertTrue(np.allclose(1/np.sum(p*p,1),30,atol=.5))
        # Extremely sharp kernel must trigger the floor even under LOO.
        p=model.raw_probability(d,.001,True)
        w,_=model.shrink(p,True)
        self.assertGreaterEqual((1/np.sum(w*w,1)).min(),30-1e-10)
        d2=d.copy();np.fill_diagonal(d2,100)
        np.testing.assert_allclose(model.raw_probability(d,.1,True),model.raw_probability(d2,.1,True))
        np.testing.assert_allclose(model.local_tau(d2,True),tau)

    def test_rank_gradient_with_and_without_ess_constraint(self):
        r=np.random.default_rng(50);n=100
        t=r.uniform(1,1600,n);e=r.integers(0,2,n);ctx=model.prepare(t,e)
        x=r.normal(size=(4,n));d=np.abs(x[:,:,None]-x[:,None,:])
        d=d[:,ctx['order']][:,:,ctx['order']]
        p=np.array([.25]*4);theta=np.array([.2,-.1,.1,-.2])
        self.assertAlmostEqual(ctx['pair_weight'].sum(),1)
        self.assertTrue(np.all(ctx['e'][ctx['i']]==1))
        self.assertTrue(np.all(ctx['t'][ctx['i']]<=ctx['t'][ctx['j']]))
        for tau in [.02,.5,model.local_tau(np.mean(d,axis=0),True)]:
            f=lambda z:model.objective(z,d,p,tau,ctx)
            self.assertLess(check_grad(lambda z:f(z)[0],lambda z:f(z)[1],theta),1e-6)

    def test_source_only_and_exact_v49(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp);fixture(root);c=data.load_source(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            source,query,_=metric.build(c,a,b);y=c.patients.loc[a]
            t=y.PROGRESSDAY.to_numpy()-99;e=y.PROGRESS.to_numpy()
            preds,info,weights=model.fit_views(source,query,t,e,b)
            baseline,*_=old.fit_views(source,query,t,e,b)
            pd.testing.assert_frame_equal(preds['v49_control'],baseline['adaptive_local'],check_exact=True)
            pd.testing.assert_frame_equal(preds['all_fixed'],baseline['all_local'],check_exact=True)
            self.assertFalse(any(r['block']=='recording' for r in weights if r['model'] not in ('v49_control','all_fixed')))
            # Changing unrelated query features/labels cannot affect fitting or the
            # prediction for the unmodified query patient.
            first=b[:1];rest=b[1:]
            for frame in (*c.numeric.values(),*c.nominal.values()):frame.loc[rest,:]=999
            for records in c.history_codes.values():
                for i in rest:records[i]={999.:100}
            c.patients.loc[b,'PROGRESS']=1-c.patients.loc[b,'PROGRESS']
            c.patients.loc[b,'PROGRESSDAY']+=800
            s2,q2,_=metric.build(c,a,b)
            after,inf2,w2=model.fit_views(s2,q2,t,e,b)
            for k in source:np.testing.assert_array_equal(source[k],s2[k])
            self.assertEqual(weights,w2)
            for k in preds:pd.testing.assert_frame_equal(preds[k].loc[first],after[k].loc[first],check_exact=False,atol=1e-12,rtol=0)

    def test_full_report_and_benchmark_integrity(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp)/'raw';root.mkdir();fixture(root)
            dest=Path(tmp)/'full'
            decision=run.run(argparse.Namespace(root=root,dest=dest,mode='full',draws=20,benchmark=None,v47=None,v48=None,v49=None))
            self.assertEqual(decision['folds'],20);self.assertEqual(decision['domain_holdouts'],6)
            self.assertTrue(decision['checks']['full_grid'])
            self.assertFalse(decision['next_stage']);self.assertFalse(decision['submission_ready'])
            f=pd.read_csv(dest/'oof.csv')
            self.assertEqual(len(f),600);self.assertFalse(f.duplicated(['split','seed',data.ID]).any())
            self.assertTrue(f[model.PRIMARY].between(0,1).all())
            self.assertTrue(f[model.PRIMARY+'_risk_180'].le(f[model.PRIMARY+'_risk_365']).all())
            self.assertTrue(f[model.PRIMARY+'_risk_365'].le(f[model.PRIMARY+'_risk_730']).all())
            m=json.loads((dest/'manifest.json').read_text())
            self.assertNotIn('test.csv',m['source_files'])
            for name,digest in m['output_sha256'].items():self.assertEqual(run.sha(dest/name),digest)
            folds=pd.read_csv(dest/'folds.csv');holdouts=pd.read_csv(dest/'domain_holdouts.csv')
            prior=Path(tmp)/'v49';prior.mkdir()
            for frame,name in [(folds,'folds.csv'),(holdouts,'domain_holdouts.csv')]:
                frame.assign(adaptive_local=frame.v49_control).to_csv(prior/name,index=False)
            pm=dict(protocol='v49_independent_multiview_local_survival_v1',mode='full',seeds=run.SEEDS,
                    source_files=m['source_files'],output_sha256={k:run.sha(prior/k) for k in ('folds.csv','domain_holdouts.csv')})
            (prior/'manifest.json').write_text(json.dumps(pm))
            compared=run.compare_benchmark(prior,root,folds,holdouts,'v49')
            self.assertEqual(len(compared),26)
            np.testing.assert_allclose(compared.gain_over_v49_adaptive_local,compared[model.PRIMARY]-compared.v49_control)
            folds.assign(adaptive_local=.1).to_csv(prior/'folds.csv',index=False)
            with self.assertRaises(ValueError):run.compare_benchmark(prior,root,folds,holdouts,'v49')
            pm['output_sha256']['folds.csv']=run.sha(prior/'folds.csv')
            (prior/'manifest.json').write_text(json.dumps(pm))
            with self.assertRaisesRegex(ValueError,'does not reproduce'):run.compare_benchmark(prior,root,folds,holdouts,'v49')


if __name__=='__main__':unittest.main()

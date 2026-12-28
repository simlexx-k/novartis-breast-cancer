"""Synthetic source-only distances, metric derivatives and full reporting."""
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
from . import metric,model
from . import __main__ as run


class Tests(unittest.TestCase):
    def test_curve_ties_and_ess(self):
        t=np.array([90.,180.]);e=np.array([1,0])
        w=np.array([[.5,.5],[.25,.75]])
        result=model.curve(w,t,e)
        s=np.exp(-w[:,0])
        np.testing.assert_allclose(result['risk'],1-(90+(1095-90)*s)/1095)
        np.testing.assert_allclose(result['risk_180'],1-s)
        w2=model.weights(np.r_[0.,np.ones(99)][None,:],.015)
        self.assertGreaterEqual(1/(w2*w2).sum(),30-1e-10)
        self.assertAlmostEqual(w2.sum(),1.)
        w3=model.weights(np.zeros((1,5)),.1)
        np.testing.assert_allclose(w3,.2)
        np.testing.assert_allclose(model.curve(w,t,np.zeros(2))['risk'],0.)
        # Event and censor tied at day 90 share the same risk set.
        np.testing.assert_allclose(model.curve(w,np.array([90.,90.]),e)['risk'],result['risk'])

    def test_censoring_and_derivative(self):
        rng=np.random.default_rng(49)
        t=rng.uniform(1,1500,60);e=np.arange(60)%3!=0
        y,cw,hs=model.censor_status(t,e.astype(int))
        self.assertTrue(len(hs)>0)
        self.assertTrue((cw[y==1]>=1).all())
        for yi,wi,h in zip(y,cw,hs):
            self.assertTrue((wi[(e==0)&(t<=h)]==0).all())
            np.testing.assert_array_equal(yi,(e&(t<=h)).astype(float))
        x=rng.uniform(size=(3,60))
        d=np.abs(x[:,:,None]-x[:,None,:])
        p=np.array([.5,.25,.25]);theta=np.array([.1,-.2,.3])
        f=lambda a:model.objective(a,d,p,.1,y,cw)
        self.assertLess(check_grad(lambda z:f(z)[0],lambda z:f(z)[1],theta),1e-6)
        # Self distance never enters the LOO loss.
        d2=d.copy()
        for mat in d2:np.fill_diagonal(mat,.99)
        np.testing.assert_allclose(f(theta)[0],model.objective(theta,d2,p,.1,y,cw)[0])
        # Direct censoring-KM example at first known horizon.
        tt=np.r_[np.arange(10)+1,np.arange(10)+200,np.arange(10)+300].astype(float)
        ee=np.r_[np.zeros(5),np.ones(25)].astype(int)
        yy,ww,hh=model.censor_status(tt,ee)
        i=hh.index(180)
        np.testing.assert_allclose(ww[i,:5],0)
        np.testing.assert_allclose(ww[i,5:],30/25)

    def test_composition_and_missing_neutral(self):
        a=pd.Index([f'a{i}' for i in range(20)]);b=pd.Index(['q1','q2','q3'])
        rec={i:({1.:2,2.:1} if j%2==0 else {1.:1,2.:2}) for j,i in enumerate(a)}
        rec.update(q1={1.:20,2.:10},q2={1.:2,2.:1},q3={999.:1})
        v,valid=metric.profiles(rec,a,b)
        np.testing.assert_allclose(v[-3],v[-2]);self.assertFalse(valid[-1])
        d,audit=metric.group_distance([('profile',(v,valid))],20,3)
        np.testing.assert_allclose(d[-3],d[-2])
        np.testing.assert_allclose(d[-1],audit['neutral'])
        self.assertGreater(audit['neutral'],0.)
        self.assertIn('PriorMED:PTMEDBRESP',metric.RESPONSE)

    def test_validation_mutation_does_not_change_source(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp);fixture(root);c=data.load_source(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            def fit():
                s,q,audit=metric.build(c,a,b)
                y=c.patients.loc[a]
                pred,info,weights=model.fit_views(s,q,y.PROGRESSDAY.to_numpy()-99,y.PROGRESS.to_numpy(),b)
                return s,q,audit,pred,weights
            s,q,audit,pred,w=fit()
            for frame in [*c.numeric.values(),*c.nominal.values()]:
                frame.loc[b,:]=999
            for rec in c.history_codes.values():
                for i in b: rec[i]={999.:100}
            c.patients.loc[b,'PROGRESS']=1-c.patients.loc[b,'PROGRESS']
            c.patients.loc[b,'PROGRESSDAY']+=200
            s2,q2,audit2,pred2,w2=fit()
            self.assertEqual(list(s),list(s2))
            self.assertEqual(w,w2)
            for k in s:np.testing.assert_array_equal(s[k],s2[k])
            self.assertTrue(any(not np.array_equal(q[k],q2[k]) for k in q))
            for r1,r2 in zip(audit,audit2):
                self.assertEqual(r1['neutral'],r2['neutral'])
            self.assertFalse(any('999' in str(r) for r in w2))

    def test_full_reporting_and_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp)/'raw';root.mkdir();fixture(root)
            dest=Path(tmp)/'full'
            decision=run.run(argparse.Namespace(root=root,dest=dest,mode='full',draws=20,benchmark=None,v47=None,v48=None))
            self.assertEqual(decision['folds'],20)
            self.assertEqual(decision['domain_holdouts'],6)
            self.assertTrue(decision['checks']['full_grid'])
            self.assertFalse(decision['next_stage'])
            self.assertFalse(decision['submission_ready'])
            f=pd.read_csv(dest/'oof.csv')
            self.assertEqual(len(f),600)
            self.assertFalse(f.duplicated(['split','seed',data.ID]).any())
            self.assertTrue(f[model.PRIMARY].between(0,1).all())
            self.assertTrue(f[model.PRIMARY+'_risk_180'].le(f[model.PRIMARY+'_risk_365']).all())
            self.assertTrue(f[model.PRIMARY+'_risk_365'].le(f[model.PRIMARY+'_risk_730']).all())
            m=json.loads((dest/'manifest.json').read_text())
            self.assertNotIn('test.csv',m['source_files'])
            self.assertEqual(m['raw_loader_sha256'],run.sha(data.__file__))
            for file,digest in m['output_sha256'].items():self.assertEqual(digest,run.sha(dest/file))
            weights=pd.read_csv(dest/'metric_weights.csv')
            np.testing.assert_allclose(weights.fillna('').groupby(['scope','split','seed','fold','domain','model']).weight.sum(),1.)
            folds=pd.read_csv(dest/'folds.csv');holdouts=pd.read_csv(dest/'domain_holdouts.csv')
            old=Path(tmp)/'v48';old.mkdir()
            for frame,name in [(folds,'folds.csv'),(holdouts,'domain_holdouts.csv')]:
                frame.assign(history_forest=.61).to_csv(old/name,index=False)
            (old/'manifest.json').write_text(json.dumps(dict(protocol='v48_independent_honest_survival_forest_v1',
                mode='full',seeds=run.SEEDS,source_files=m['source_files'],
                output_sha256={k:run.sha(old/k) for k in ('folds.csv','domain_holdouts.csv')})))
            compared=run.compare_benchmark(old,root,folds,holdouts,'v48')
            self.assertEqual(len(compared),26)
            np.testing.assert_allclose(compared.gain_over_v48_history_forest,compared[model.PRIMARY]-.61)
            (old/'folds.csv').write_text('tampered')
            with self.assertRaises(ValueError):run.compare_benchmark(old,root,folds,holdouts,'v48')


if __name__=='__main__':
    unittest.main()

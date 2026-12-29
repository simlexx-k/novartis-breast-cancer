"""Synthetic isolation, loss, representation and export checks."""
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from .build import notebook
from .encoder import MaskedEncoder, masked_batch, objective
from .innovation import loo_residual, innovations
from .frontier import compare
from .model import comparison_graph, kernel_scores, predict, horizon_target, combine
from .panel import BLOCKS
from v64.model import pairs


class V66Tests(unittest.TestCase):
    def setUp(self):
        pool = threadpool_limits(limits=1)
        self.addCleanup(pool.restore_original_limits)
        r = self.rng = np.random.default_rng(66)
        latent = r.normal(size=(250,3))
        self.x = pd.DataFrame({f"{name}__{j}":latent[:,j]+.15*r.normal(size=250)
                               for name in BLOCKS for j in range(3)})
        self.aux = pd.DataFrame({"count":(latent[:,0]>0).astype(float)})
        self.y = pd.DataFrame({"PROGRESSDAY":100+r.uniform(1,1300,250),"PROGRESS":np.arange(250)%2})

    def test_analytic_encoder_gradients(self):
        shapes = [(4,3),(3,),(3,6),(6,)]
        x = self.rng.normal(size=(12,4))
        y = self.rng.normal(size=(12,6))
        w = self.rng.uniform(size=y.shape)
        def obj(a):
            parts = np.split(a,np.cumsum([np.prod(s) for s in shapes])[:-1])
            params = [v.reshape(s) for v,s in zip(parts,shapes)]
            cost, grad = objective(params,x,y,w)
            return cost,np.concatenate([v.ravel() for v in grad])
        start = self.rng.normal(size=sum(np.prod(s) for s in shapes))*.1
        self.assertLess(check_grad(lambda a:obj(a)[0],lambda a:obj(a)[1],start),1e-5)

    def test_mask_and_unobserved_values(self):
        x = np.ones((3,6))
        obs = x>0
        obs[1,3] = False
        inp,w = masked_batch(x,obs,np.array([0,0,1,1,2,2]),np.arange(3),4)
        np.testing.assert_equal(inp,[[0,0,1,1],[1,1,0,0],[1,1,1,1]])
        np.testing.assert_equal(w,[[.5,.5,0,0,0,0],[0,0,1,0,0,0],[0,0,0,0,.5,.5]])

    def test_forecast_and_isolation(self):
        m = MaskedEncoder().fit(self.x.iloc[:200],self.aux.iloc[:200])
        held = self.x.iloc[200:].copy()
        self.assertGreater(m.reconstruction(held)["recon_later"],.6)
        a = m.encode(held)
        held.iloc[-1,:] = 1e9
        np.testing.assert_allclose(a[:-1],m.encode(held)[:-1])
        self.assertFalse(np.allclose(m.encode(held,False),m.encode(held)))
        with self.assertRaises(ValueError):
            MaskedEncoder().fit(self.x,self.aux.iloc[::-1])

    def test_ranker_matches_direct_pair_loss(self):
        x = self.rng.normal(size=(12,4))
        z = self.rng.normal(size=(9,4))
        t = np.array([1,1,1,2,3,4,4,7,8,9,10,10])
        e = np.arange(12)%2
        i,j = pairs(t,e)
        lap, votes = comparison_graph(t,e)
        diff = np.eye(len(x))[i]-np.eye(len(x))[j]
        np.testing.assert_allclose(lap,diff.T@diff/len(diff))
        np.testing.assert_allclose(votes,diff.mean(0))
        def explicit(a):
            return np.column_stack([a/2.,(a[:,:,None]*a[:,None,:]).reshape(len(a),-1)/8.])
        design = diff@explicit(x)
        w = np.linalg.solve(design.T@design/len(diff)+.055*np.eye(design.shape[1]),design.mean(0))
        expected = explicit(z)@w
        np.testing.assert_allclose(kernel_scores(x,z,(lap,votes)),expected,atol=1e-11)
        with self.assertRaises(ValueError):
            comparison_graph(t,np.zeros_like(t))

    def test_early_censors_get_no_unknown_targets(self):
        t = np.r_[3., np.repeat(45., 6), np.repeat(1100., 6)]
        e = np.r_[0, np.ones(6),np.zeros(6)]
        y,w = horizon_target(t,e)
        self.assertEqual(w[0],0.)
        np.testing.assert_allclose(y[1:7],1.)
        np.testing.assert_allclose(y[7:],0.)

    def test_within_study_aggregation(self):
        study = pd.Series([1,2,1,2])
        a = np.array([1.,2.,1.,4.])
        s = combine({"v66":(a,a)},study)
        np.testing.assert_allclose(s.v66,[.75,.5,.75,1.])
        with self.assertRaises(ValueError):
            combine({"v66":(a,a)},study*3)

    def test_loo_forecast_matches_explicit_refits(self):
        x = np.column_stack([np.ones(60),self.rng.normal(size=(60,5))])
        y = self.rng.normal(size=60)
        y[5] = np.nan
        residual, test = loo_residual(x,y,x[:8],y[:8],10.)
        for i in (0,7,12,47):
            keep = np.isfinite(y) & (np.arange(len(y))!=i)
            a = x[keep]
            coef = np.linalg.solve(a.T@a+np.diag([0]+[10]*5),a.T@y[keep])
            self.assertAlmostEqual(residual[i],y[i]-x[i]@coef,places=11)
        self.assertEqual(residual[5],0.)
        self.assertEqual(test[5],0.)

    def test_change_query_isolation(self):
        train,query = self.x.iloc[:200],self.x.iloc[200:].copy()
        a,b,_ = innovations(train,query)
        query.iloc[0,:] = 1e7
        c,d,_ = innovations(train,query)
        np.testing.assert_equal(a,c)
        np.testing.assert_allclose(b[1:],d[1:])

    def test_pair_credit_accounting(self):
        t = np.arange(100)
        r = compare(t,np.ones(100),self.rng.normal(size=100),self.rng.normal(size=100))
        self.assertAlmostEqual(r["v20"]+r["potential_gain"],r["hindsight"])
        self.assertAlmostEqual(r["v66"]+r["potential_loss"],r["hindsight"])

    def test_production_parity_and_outcome_isolation(self):
        a,b = slice(0,200), slice(200,None)
        study = pd.Series(2,index=self.x.iloc[b].index)
        args = (self.x.iloc[a],self.x.iloc[a],self.aux.iloc[a],self.y.iloc[a],
                self.x.iloc[b],self.x.iloc[b],study)
        control,_ = predict(*args,controls=True)
        final,_ = predict(*args)
        pd.testing.assert_series_equal(control.v66,final.v66)
        with self.assertRaises(ValueError):
            predict(*args[:4], self.x.iloc[a], self.x.iloc[a], study)

    def test_offline_notebook(self):
        env = {}
        for cell in notebook()["cells"][1:-1]:
            src = "".join(cell["source"])
            self.assertNotIn("from v63",src)
            self.assertNotIn("artifacts/",src)
            exec(compile(src,cell["id"],"exec"),env)
        self.assertIn("submit",env)


if __name__=="__main__":
    unittest.main()

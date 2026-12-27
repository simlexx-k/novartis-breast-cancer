import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

import v41_rank as rank
import v41_audit as run
from v39.test_v39 import cohort


def fixture(n=150):
    p, flags, _ = cohort(n)
    rng = np.random.default_rng(410)
    x = pd.DataFrame({k:rng.integers(0,3,n).astype(float) if k in rank.CAT
                      else rng.normal(size=n) for k in rank.FIELDS}, index=p.index)
    x.loc[x.index[::11],rank.CAT[0]]=np.nan
    p["PROGRESSDAY"]=100+np.argsort(np.argsort(x[rank.NUM[0]].to_numpy()))*10
    return p, flags, x


class V41Tests(unittest.TestCase):
    def test_nominal_neutral_and_query_invariance(self):
        p,_,x=fixture()
        a,b=x.iloc[:100],x.iloc[100:].copy()
        d=rank.Design(a)
        first=b.index[0]
        b.loc[first,rank.CAT[0]]=999
        arr=d.transform(b)
        cols=np.array(d.names)==rank.CAT[0]
        self.assertTrue(cols.any())
        np.testing.assert_array_equal(arr[0,cols],0.)
        b.loc[first,rank.CAT[0]]=np.nan
        np.testing.assert_array_equal(d.transform(b),arr)
        np.testing.assert_array_equal(d.transform(b.iloc[::-1])[::-1],arr)
        rec=np.array([n in rank.FAMILIES["rec"] for n in d.names])
        sites=np.array([n in rank.FAMILIES["sites"] for n in d.names])
        np.testing.assert_array_equal(d.masks[rank.JOINT],~(rec|sites))
        self.assertNotIn(rank.JOINT,rank.TRAIN_VIEWS)

    def test_gradient(self):
        rng=np.random.default_rng(10)
        x=rng.normal(size=(31,5))
        i,j=np.triu_indices(len(x),1)
        g=np.stack([np.ones(len(i)),(i%2==0).astype(float)])
        g/=g.sum(axis=1,keepdims=True)
        masks=np.array([[1,1,1,1,1],[0,1,1,0,1]])
        beta=rng.normal(size=5)*.1
        for robust in (False,True):
            def f(b):return rank.objective(b,x,i,j,g,masks,robust)[0]
            def h(b):return rank.objective(b,x,i,j,g,masks,robust)[1]
            self.assertLess(check_grad(f,h,beta),1e-6)

    def test_environment_weights_and_constant_flags(self):
        p,f,_=fixture()
        i,j=rank.pairs(p)
        f["constant"]=True
        names,g=rank.environments(f,i,j)
        self.assertEqual(names[0],"all")
        self.assertGreater(len(names),1)
        self.assertFalse(any("constant" in k for k in names))
        np.testing.assert_allclose(g.sum(axis=1),1.)

    def test_disjoint_fit_prediction_and_mask(self):
        p,f,x=fixture()
        a,v=p.index[:120],p.index[120:]
        with threadpool_limits(1):
            y,info=rank.fit_predict(x.loc[a],p.loc[a],f.loc[a],x.loc[v])
            z,_=rank.fit_predict(x.loc[a],p.loc[a],f.loc[a],x.loc[v[::-1]])
        pd.testing.assert_frame_equal(y,z.loc[v])
        self.assertEqual({r["head"] for r in info},set(rank.MODES))
        self.assertTrue(np.isfinite(y.to_numpy()).all())
        i,j=rank.pairs(p.loc[v])
        self.assertGreater(run.audit.metrics.credits(i,j,y.pooled_full).mean(),.7)
        with self.assertRaises(ValueError):
            rank.fit_predict(x.loc[a],p.loc[a],f.loc[a],x.loc[a])

    def test_smoke_and_full_report(self):
        p,f,x=fixture()
        jobs=list(run.base.jobs(p,"full"))
        domains=list(run.base.prior.holdouts(f))
        def grid(js):
            return {k:pd.DataFrame({"v27_primary":np.linspace(0,1,len(v)),
                                    "v39_primary":np.linspace(1,0,len(v))},index=v) for k,a,v in js}
        with threadpool_limits(1):
            smoke,choice=run.evaluate(p,f,x,list(run.base.jobs(p,"smoke")),[],grid(jobs),{},"smoke",2000)
            self.assertEqual(choice["folds"],2)
            self.assertFalse(choice["research_signal"])
            self.assertFalse(choice["submission_ready"])
            # Exercise full evaluation with a small bootstrap on synthetic data.
            full,choice=run.evaluate(p,f,x,jobs,domains,grid(jobs),grid(domains),"full",50)
        self.assertEqual(choice["folds"],20)
        self.assertEqual(choice["domain_holdouts"],6)
        self.assertEqual(len(full["paired.csv"]),8)
        self.assertEqual(len(full["oof.csv"]),4*len(p))
        self.assertFalse(choice["promote"])
        json.dumps(choice,allow_nan=False)

if __name__=="__main__":unittest.main()

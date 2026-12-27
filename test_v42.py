import unittest
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import v42_model as model
import v42_audit as audit
from v39.test_v39 import cohort
from v39 import model as prior
from v33.test_v33 import ClinicalStub
from v36.model import centered_trace
from v31.model import rank


def fixture(n=210):
    p,f,views=cohort(n)
    profiles=np.array([[0,1,0,1,0,0],[1,0,1,0,0,0],[1,1,0,0,1,0]],float)
    sites=pd.DataFrame(profiles[np.arange(n)%3],index=p.index,columns=model.SITES)
    return p,f,views,sites


class V42Tests(unittest.TestCase):
    def test_site_neutral_and_query_invariant(self):
        p,f,views,s=fixture()
        a,v=s.iloc[:160],s.iloc[160:].copy()
        v.iloc[0,:]=99
        for co in (False,True):
            x,y,n=model.site_map(a,v,co)
            xx,yy,nn=model.site_map(a,v.iloc[::-1],co)
            np.testing.assert_array_equal(x,xx)
            np.testing.assert_array_equal(y,yy[::-1])
            self.assertEqual(n,nn)
            np.testing.assert_array_equal(y[0],0.)
        with self.assertRaises(ValueError):model.site_map(a,a)

    def test_psd_trace_and_query_invariance(self):
        p,f,views,s=fixture()
        v=p.index[-20:];a=p.index[:-20]
        x=views["full"].loc[a].to_numpy();z=views["full"].loc[v].to_numpy()
        with threadpool_limits(1):
            g,info=model.make_grams(x,z,s.loc[a],s.loc[v])
            gg,_=model.make_grams(x,z[::-1],s.loc[a],s.loc[v[::-1]])
            for name,(k,q) in g.items():
                self.assertGreater(np.linalg.eigvalsh(k).min(),-1e-8)
                self.assertAlmostEqual(centered_trace(k),info["base_trace"])
                np.testing.assert_allclose(k,gg[name][0],atol=1e-12)
                np.testing.assert_allclose(q,gg[name][1][::-1],atol=1e-12)
            self.assertFalse(np.allclose(g["site_additive"][0],g["site_interaction"][0]))
            constant=s*0
            g,_=model.make_grams(x,z,constant.loc[a],constant.loc[v])
            for name in model.HEADS:np.testing.assert_array_equal(g[name][0],g["kernel_control"][0])

    def test_real_fit_exact_preexisting_control(self):
        p,f,views,s=fixture(105);a,v=p.index[:80],p.index[80:]
        with threadpool_limits(1):
            x,info=model.fit(ClinicalStub,views,s,p.loc[a],v)
            old,_=prior.fit(ClinicalStub,views,p.loc[a],v)
            pd.testing.assert_series_equal(x.kernel_control,old.full,check_names=False)
            y,_=model.fit(ClinicalStub,views,s,p.loc[a],v[::-1])
            pd.testing.assert_frame_equal(x,y.loc[v])
        self.assertTrue(x.apply(lambda z:z.between(0,1)).all().all())
        with self.assertRaises(ValueError):model.fit(ClinicalStub,views,s,p.loc[a],a)

    def test_pattern_exclusion_and_no_outcome_selection(self):
        p,f,views,s=fixture()
        jobs=list(model.site_holdouts(s))
        self.assertEqual(len(jobs),3)
        for key,a,v in jobs:
            self.assertEqual(len(v),70)
            self.assertFalse(len(a.intersection(v)))
            self.assertTrue(model.patterns(s.loc[v]).eq(key).all())
            self.assertFalse(model.patterns(s.loc[a]).eq(key).any())
        self.assertEqual([k for k,_,_ in jobs],[k for k,_,_ in model.site_holdouts(s)])
        self.assertEqual(list(model.site_holdouts(s.iloc[:40])),[])

    def test_zero_correction_preserves_order(self):
        p,_,_,_=fixture(30)
        x=pd.Series(np.linspace(.1,.9,len(p)),index=p.index)
        y=x.iloc[::-1].set_axis(p.index)
        pd.testing.assert_series_equal(model.correction(x,y,y),rank(x))

    def test_report_and_provenance_guard(self):
        p,f,views,s=fixture()
        jobs=list(audit.base.jobs(p,"full"))
        domains=list(audit.base.prior.holdouts(f))
        def fake(module,views,sites,labels,v):
            h=pd.Series(np.linspace(.1,.9,len(v)),index=v)
            return pd.DataFrame(dict(kernel_control=h,site_additive=1-h,site_interaction=h),index=v),{}
        def grid(jobs):
            return {k:pd.DataFrame(dict(v27_primary=np.linspace(.1,.9,len(v)),
                v39_primary=np.linspace(.1,.9,len(v)),kernel_control=np.linspace(.1,.9,len(v))),index=v)
                for k,a,v in jobs}
        with threadpool_limits(1):
            report,choice=audit.evaluate(None,p,f,views,s,jobs,domains,grid(jobs),grid(domains),"full",40,fit=fake)
            corrupt=grid(jobs);corrupt[jobs[0][0]].kernel_control=.5
            with self.assertRaisesRegex(ValueError,"differs from verified"):
                audit.evaluate(None,p,f,views,s,jobs[:1],[],corrupt,{},"smoke",40,fit=fake)
        self.assertEqual(choice["site_pattern_holdouts"],3)
        self.assertEqual(len(report["head_paired.csv"]),4)
        self.assertEqual(len(report["paired.csv"]),12)
        self.assertEqual(len(report["oof.csv"]),4*len(p))
        self.assertFalse(choice["submission_ready"])
        self.assertFalse(choice["promote"])
        json.dumps(choice,allow_nan=False)


if __name__=="__main__":unittest.main()

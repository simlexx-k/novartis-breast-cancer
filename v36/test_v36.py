"""Synthetic kernel, cohort-isolation, evaluation and decision integrity tests."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from probit_tuning import fit_kernel_arrays
from v20 import search
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from v33.test_v33 import ClinicalStub
from v35.test_v35 import synthetic_views
from v35 import panel
from . import model
from .__main__ import COLUMNS,DRIFTS,evaluate,gate


def example():
    rng=np.random.default_rng(360)
    ids=pd.Index([str(i) for i in range(100)],name=panel.ID)
    y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=rng.integers(100,1800,80),
                        PROGRESS=rng.integers(0,2,80)),index=ids[:80])
    return synthetic_views(ids),y,ids[80:]


class V36Tests(unittest.TestCase):
    def test_kernel_geometry_normalization(self):
        rng=np.random.default_rng(361)
        a=rng.normal(size=(30,8))
        a[1]=a[0]  # duplicated feature vector, distinct patients
        b=rng.normal(size=(12,8))
        mats,info=model.kernel_matrices(a,b)
        p,pq=mats["kernel_control"]
        r,rq=mats["kernel_rbf"]
        h,hq=mats["kernel_hybrid"]
        np.testing.assert_allclose(r.mean(0),0.,atol=1e-12)
        np.testing.assert_allclose(rq.mean(1),0.,atol=1e-12)
        np.testing.assert_allclose(h,.5*p+.5*r,atol=1e-12)
        np.testing.assert_allclose(hq,.5*pq+.5*rq,atol=1e-12)
        for g,_ in mats.values():
            self.assertGreaterEqual(np.linalg.eigvalsh(g).min(),-1e-10)
            self.assertAlmostEqual(model.centered_trace(g),info["poly_centered_trace"],places=11)
        # Source-only scale and centering cannot depend on target size or distribution.
        _,other=model.kernel_matrices(a,b*100)
        self.assertEqual(info,other)
        single,_=model.kernel_matrices(a,b[:1])
        for k in mats:
            np.testing.assert_allclose(single[k][1][0],mats[k][1][0],rtol=0,atol=1e-12)
        with self.assertRaises(ValueError):
            model.kernel_matrices(np.ones_like(a),b)

    def test_solver_matches_original_and_gradient(self):
        x,y,q=example()
        with threadpool_limits(limits=1):
            a,b,_=model.prepare(ClinicalStub,x,y.index,q)
            g,_=model.kernel_matrices(a,b["full"])
            raw=fit_kernel_arrays(a,y,b["full"],q,[model.RIDGE])[model.RIDGE]
            actual,_=model.fit_grams(*g["kernel_control"],y,q)
            pd.testing.assert_frame_equal(raw,actual,atol=1e-11,rtol=1e-11)
            factor=cholesky(g["kernel_hybrid"][0]+1e-10*np.eye(len(a)),lower=True)
            i,j=search.pairs(y)
            w=np.full(len(i),1/len(i))
            beta=np.random.default_rng(362).normal(scale=.1,size=len(y))
            args=(factor,i,j,w)
            err=check_grad(lambda z:model.objective(z,*args)[0],
                           lambda z:model.objective(z,*args)[1],beta)
            self.assertLess(err,2e-6)

    def test_query_and_stress_source_exclusion(self):
        x,y,q=example()
        with threadpool_limits(limits=1):
            original,info=model.fit(ClinicalStub,x,y,q)
            a,b,_=model.prepare(ClinicalStub,x,y.index,q)
            raw=fit_kernel_arrays(a,y,b["full"],q,[model.RIDGE])[model.RIDGE]
            pd.testing.assert_series_equal(original["full"].kernel_control,
                model.combine(ClinicalStub,raw),check_names=False)
            changed={k:v.copy() for k,v in x.items()}
            for k in panel.VIEWS[1:]:
                changed[k].loc[y.index,:]=1e6
            zz,ii=model.fit(ClinicalStub,changed,y,q)
            self.assertEqual(info,ii)
            for k in panel.VIEWS:
                pd.testing.assert_frame_equal(original[k],zz[k])
            # Changing a query view may change its ranks, never the full-view fit.
            changed["combined"].loc[q,:]=-1e6
            pert,detail=model.fit(ClinicalStub,changed,y,q)
            pd.testing.assert_frame_equal(original["full"],pert["full"])
            self.assertEqual(info["fits"],detail["fits"])
            self.assertEqual(info["median_sq_distance"],detail["median_sq_distance"])
            # Query outcomes are not passed. Overlapping fit/query and outcome
            # columns in the view schema are explicit errors.
            with self.assertRaises(ValueError):
                model.fit(ClinicalStub,x,y,y.index[-1:].append(q))
            bad={k:v.assign(PROGRESS=0) for k,v in x.items()}
            with self.assertRaises(ValueError):
                model.fit(ClinicalStub,bad,y,q)

    def test_gate_requires_material_gain_and_stress(self):
        data={k:.64 for k in COLUMNS}
        data.update(v27_primary=.65,kernel_control=.64,kernel_rbf=.641,
                    kernel_hybrid=.65,rbf_corrected=.6505,v36_primary=.652)
        f=pd.DataFrame([dict(zip(search.KEYS,k),active_query_views=5,combined_changed=.8,**data)
                        for k in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
                             folds=15,wins=15,draws=2000)
                        for s in search.SEEDS for c,g in (("v27_primary",.002),("rbf_corrected",.0015))])
        d=pd.DataFrame([dict(domain=f"{c}={v}",active_query_views=5,combined_changed=.8,
                            gain_over_rbf=.009,gain_over_control=.01,
                            **{k:data[k] for k in model.SCORES}) for c in panel.DOMAINS for v in (0,1)])
        sr=pd.DataFrame([dict(zip(search.KEYS,k),view=view,kernel_control=.61,kernel_rbf=.62,
                              kernel_hybrid=.63,**dict(zip(DRIFTS,[.2,.15,.1])))
                         for k in sorted(EXPECTED) for view in panel.VIEWS[1:]])
        r=gate(f,b,d,sr,True,"screen",2000)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        b.loc[0,"lower"]=-.0001
        self.assertFalse(gate(f,b,d,sr,True,"screen",2000)["screen_ready"])
        b.loc[0,"lower"]=.0001
        sr.loc[sr.view.eq(panel.HELD_VIEW),"kernel_hybrid"]=.60
        self.assertFalse(gate(f,b,d,sr,True,"screen",2000)["screen_ready"])
        with self.assertRaises(ValueError):
            gate(f,b,d,sr.iloc[:-1],True,"screen",2000)
        b.loc[0,"gain"]=.05
        with self.assertRaises(ValueError):
            gate(f,b,d,sr,True,"screen",2000)

    def test_complete_synthetic_screen_and_smoke(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            rng=np.random.default_rng(363)
            flags=pd.DataFrame({k:rng.random(len(p))<.5 for k in panel.DOMAINS},index=p.index)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            for mode,n,domains,paired in (("smoke",2,0,0),("screen",30,6,4)):
                dest=root/mode;dest.mkdir()
                r=evaluate(ClinicalStub,p,exact,flags,synthetic_views(p.index),dest,mode,2000)
                self.assertEqual(r["folds"],n)
                self.assertFalse(r["promote"])
                self.assertTrue(r["checks"]["repeatability"])
                self.assertTrue(r["checks"]["view_support"])
                self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),domains)
                self.assertEqual(len(pd.read_csv(dest/"paired.csv")),paired)
                self.assertEqual(len(pd.read_csv(dest/"head_paired.csv")),paired)
                self.assertEqual(len(pd.read_csv(dest/"stress_folds.csv")),5*n)
                oof=pd.read_csv(dest/"oof.csv")
                self.assertFalse(oof.duplicated(["split","seed",panel.ID]).any())
                if mode=="screen":
                    self.assertEqual(len(oof),6*len(p))


if __name__=="__main__":
    unittest.main()

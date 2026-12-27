"""Synthetic tests; no competition data, PFN checkpoint or external source needed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

import features as engine
from probit_tuning import polynomial_kernel,fit_kernel_arrays
from v20 import search
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from v33.test_v33 import ClinicalStub
from . import model,panel
from .__main__ import COLUMNS,DRIFTS,evaluate,gate


def synthetic_views(ids):
    rng=np.random.default_rng(350)
    full=pd.DataFrame(rng.normal(size=(len(ids),9)),index=ids)
    views={"full":full}
    for k,name in enumerate(panel.VIEWS[1:]):
        x=full.copy()
        x.iloc[:,k:k+2]=np.nan
        views[name]=x
    return views


class RawStub(ClinicalStub):
    @staticmethod
    def build_features_v3(base,tabs):
        if {"PROGRESS","PROGRESSDAY"}.intersection(base):
            raise AssertionError("Outcome leaked")
        ids=pd.Index(base.USUBJID,name=panel.ID)
        x=pd.DataFrame(index=ids)
        for key,(day,_) in engine.VISITS.items():
            if not tabs[key].empty:
                x[key]=tabs[key].groupby(panel.ID)[day].count()
        return x


class V35Tests(unittest.TestCase):
    def test_raw_measurement_masks(self):
        ids=pd.Index(["a","b"],name=panel.ID)
        base=pd.DataFrame(dict(USUBJID=ids,STUDYTYPE=2))
        tabs={}
        for k,(day,_) in engine.VISITS.items():
            tabs[k]=pd.DataFrame({panel.ID:["a"]*5+["b"]*2,
                                  day:[0,8,28,80,84,15,99]})
        for k,(day,_,_) in engine.HISTORY.items():
            tabs[k]=pd.DataFrame({panel.ID:["a","b"],day:[-20,-2]})
        raw=panel.tables_views(engine,tabs,ids)
        for k,(day,_) in engine.VISITS.items():
            self.assertLess(len(raw["scheduled"][k]),len(tabs[k]))
            self.assertTrue(raw["early"][k][day].le(28).all())
        for k in engine.HISTORY:
            for v in raw.values():
                pd.testing.assert_frame_equal(tabs[k],v[k])
        for k in ("ECG","QS1","QS2"):
            self.assertTrue(raw["combined"][k].empty)
        views,audit=panel.build_views(RawStub,engine,base,tabs)
        self.assertEqual(tuple(views),panel.VIEWS)
        self.assertTrue(views["combined"][["ECG","QS1","QS2"]].isna().all().all())
        self.assertEqual(len(audit),len(panel.VIEWS)*len(engine.VISITS))
        with self.assertRaises(ValueError):
            panel.build_views(RawStub,engine,base.assign(PROGRESS=1),tabs)
        bad=dict(tabs)
        bad["VS"]=bad["VS"].assign(VSTESTDAY=100)
        with self.assertRaises(ValueError):
            panel.tables_views(engine,bad,ids)

    def test_projected_basis_and_gradient(self):
        rng=np.random.default_rng(351)
        a=rng.normal(size=(30,8))
        source=[a,*[a+rng.normal(scale=.3,size=a.shape) for _ in panel.TRAIN_VIEWS[1:]]]
        f,basis=model.projected_basis(source)
        for x,z in zip(source[1:],basis[1:]):
            np.testing.assert_allclose(z@f.T,polynomial_kernel(x,a),atol=1e-10)
        g=model.consistency_gram(basis)
        self.assertGreaterEqual(np.linalg.eigvalsh(g).min(),-1e-10)
        i,j=np.triu_indices(len(a),1)
        w=np.full(len(i),1/len(i))
        args=(basis,i,j,w,model.TRAIN_WEIGHTS,g,model.CONSISTENCY)
        coef=rng.normal(scale=.1,size=len(a))
        err=check_grad(lambda q:model.objective(q,*args)[0],
                       lambda q:model.objective(q,*args)[1],coef)
        self.assertLess(err,2e-6)

    def test_control_and_held_view_exclusion(self):
        rng=np.random.default_rng(352)
        ids=pd.Index([str(i) for i in range(100)],name=panel.ID)
        views=synthetic_views(ids);query=ids[80:]
        y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=rng.integers(100,1800,80),
                           PROGRESS=rng.integers(0,2,80)),index=ids[:80])
        with threadpool_limits(limits=1):
            a,b,_=model.preprocess(ClinicalStub,views,y.index,query)
            raw=fit_kernel_arrays(a[0],y,b["full"],query,[model.RIDGE])[model.RIDGE]
            z,info=model.fit(ClinicalStub,views,y,query)
            pd.testing.assert_series_equal(z["full"].kernel_control,
                model.combine(ClinicalStub,raw),check_names=False)
            altered={k:v.copy() for k,v in views.items()}
            altered["combined"].loc[y.index,:]=1e6
            zz,ii=model.fit(ClinicalStub,altered,y,query)
            for k in panel.VIEWS:
                pd.testing.assert_frame_equal(z[k],zz[k])
            self.assertEqual(info,ii)
            for k in ("kernel","gap"):
                self.assertLessEqual(info["fits"]["kernel_invariant:"+k]["training_consistency_mse"],
                    info["fits"]["kernel_multi:"+k]["training_consistency_mse"]+1e-6)
            self.assertEqual(len(info["source_changed"]),4)
            # With no perturbation, three objectives reduce to the same fit.
            same={v:views["full"].copy() for v in panel.VIEWS}
            q,_=model.fit(ClinicalStub,same,y,query)
            np.testing.assert_allclose(q["full"].kernel_control,q["full"].kernel_multi,atol=1e-12)
            np.testing.assert_allclose(q["full"].kernel_multi,q["full"].kernel_invariant,atol=1e-12)
            with self.assertRaises(ValueError):
                model.fit(ClinicalStub,views,y,ids[79:])

    def test_gate_requires_invariance_and_complete_stress(self):
        data={k:.64 for k in COLUMNS}
        data.update(v27_primary=.65,kernel_control=.64,kernel_multi=.641,
                    kernel_invariant=.65,multi_corrected=.6505,v35_primary=.652)
        f=pd.DataFrame([dict(zip(search.KEYS,k),active_views=4,combined_changed=.8,**data)
                        for k in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
                             folds=15,wins=15,draws=2000)
                        for s in search.SEEDS for c,g in (("v27_primary",.002),("multi_corrected",.0015))])
        d=pd.DataFrame([dict(domain=f"{c}={v}",active_views=4,combined_changed=.8,
                            gain_over_multi=.009,gain_over_control=.01,
                            **{k:data[k] for k in model.SCORES}) for c in panel.DOMAINS for v in (0,1)])
        sr=pd.DataFrame([dict(zip(search.KEYS,k),view=view,kernel_control=.61,kernel_multi=.62,
                              kernel_invariant=.63,**dict(zip(DRIFTS,[.2,.15,.1])))
                         for k in sorted(EXPECTED) for view in panel.VIEWS[1:]])
        r=gate(f,b,d,sr,True,"screen",2000)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        sr.loc[sr.view.eq(panel.HELD_VIEW),"kernel_invariant_drift"]=.2
        self.assertFalse(gate(f,b,d,sr,True,"screen",2000)["screen_ready"])
        with self.assertRaises(ValueError):
            gate(f,b,d,sr.iloc[:-1],True,"screen",2000)

    def test_complete_synthetic_screen_and_smoke(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            rng=np.random.default_rng(353)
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
                self.assertEqual(len(pd.read_csv(dest/"stress_folds.csv")),5*n)
                oof=pd.read_csv(dest/"oof.csv")
                self.assertFalse(oof.duplicated(["split","seed",panel.ID]).any())
                if mode=="screen":
                    self.assertEqual(len(oof),6*len(p))


if __name__=="__main__":
    unittest.main()

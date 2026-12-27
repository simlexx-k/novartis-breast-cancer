"""Synthetic actual-CatBoost tests; no private dataset or PFN files needed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from probit_tuning import fit_kernel_arrays
from v20 import search
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from v33.test_v33 import ClinicalStub
from v35.test_v35 import synthetic_views
from v35 import panel
from v36.model import prepare
from . import model
from .__main__ import COLUMNS,DRIFTS,evaluate,gate


def example():
    rng=np.random.default_rng(370)
    ids=pd.Index([str(i) for i in range(100)],name=panel.ID)
    y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=rng.integers(100,1800,80),
                        PROGRESS=rng.integers(0,2,80)),index=ids[:80])
    return synthetic_views(ids),y,ids[80:]


class V37Tests(unittest.TestCase):
    def test_explicit_pair_semantics(self):
        # 0 observed at 101, 1 censored at 101, 2 observed at 101,
        # 3 censored later, 4 observed later, 5 censored before all.
        y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=[101,101,101,200,300,100],
                            PROGRESS=[1,0,1,0,1,0]))
        p,w,l=model.pair_spec(y)
        want={(0,1),(0,3),(0,4),(2,1),(2,3),(2,4)}
        self.assertEqual(set(map(tuple,p)),want)
        self.assertEqual(len(p),len(want))
        np.testing.assert_array_equal(l,[3,-2,3,-2,-2,0])
        np.testing.assert_array_equal(w["kernel"],1.)
        self.assertAlmostEqual(w["gap"].mean(),1.)
        tie=np.flatnonzero(y.PROGRESSDAY.to_numpy()[p[:,0]]==y.PROGRESSDAY.to_numpy()[p[:,1]])
        self.assertEqual(len(tie),2)
        self.assertTrue((w["gap"][tie]<w["gap"].mean()).all())
        with self.assertRaises(ValueError):
            model.pair_spec(y.assign(PROGRESS=0))

    def test_real_catboost_learns_direction_and_all_pairs(self):
        rng=np.random.default_rng(371)
        a=rng.normal(size=(100,4))
        b=rng.normal(size=(40,4))
        # Earlier observed events occur at high marker values.
        t=100+(np.argsort(np.argsort(-a[:,0]))+1)*10
        y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=t,PROGRESS=1))
        with threadpool_limits(limits=1):
            q,info=model.fit_tree_arrays(a,b,y,pd.RangeIndex(len(b)))
        self.assertEqual(info["pairs"],4950)
        self.assertEqual(set(q),{"kernel","gap"})
        self.assertEqual(info["event_censor_time_ties"],0)
        for k,z in q.items():
            self.assertLess(info["fits"][k]["train_pair_loss"],np.log(2))
            self.assertEqual(info["fits"][k]["tree_count"],model.TREE_PARAMS["iterations"])
            i,j=np.nonzero(b[:,None,0]>b[None,:,0])
            self.assertGreater(((z.to_numpy()[i]>z.to_numpy()[j])+.5*(z.to_numpy()[i]==z.to_numpy()[j])).mean(),.85)

    def test_matched_control_source_and_query_isolation(self):
        x,y,q=example()
        with threadpool_limits(limits=1):
            a,b,_=prepare(ClinicalStub,x,y.index,q)
            control=fit_kernel_arrays(a,y,b["full"],q,[model.RIDGE])[model.RIDGE]
            z,info=model.fit(ClinicalStub,x,y,q)
            pd.testing.assert_series_equal(z["full"].kernel_control,
                model.combine(ClinicalStub,control),check_names=False)
            changed={k:v.copy() for k,v in x.items()}
            for k in panel.VIEWS[1:]:
                changed[k].loc[y.index,:]=1e6
            zz,ii=model.fit(ClinicalStub,changed,y,q)
            self.assertEqual(info,ii)
            for k in panel.VIEWS:
                pd.testing.assert_frame_equal(z[k],zz[k])
            changed["combined"].loc[q,:]=-1e6
            altered,detail=model.fit(ClinicalStub,changed,y,q)
            pd.testing.assert_frame_equal(z["full"],altered["full"])
            self.assertEqual(info["fits"],detail["fits"])
            with self.assertRaises(ValueError):
                model.fit(ClinicalStub,x,y,y.index[-1:].append(q))
            with self.assertRaises(ValueError):
                model.fit(ClinicalStub,{k:v.assign(PROGRESS=1) for k,v in x.items()},y,q)

    def test_overlay_fixed_formula(self):
        idx=pd.Index(list("abcd"))
        a=pd.Series([.4,.1,.3,.1],index=idx)
        b=pd.Series([.1,.8,.2,.3],index=idx)
        expected=(.9*a.rank(pct=True)+.1*b.rank(pct=True)).round(12)
        pd.testing.assert_series_equal(model.overlay(a,b),expected)
        with self.assertRaises(ValueError):
            model.overlay(a,b.iloc[::-1])

    def test_gate_requires_material_gain_and_stress(self):
        data={k:.64 for k in COLUMNS}
        data.update(v27_primary=.65,kernel_control=.64,tree_plain=.641,tree_gap=.641,
                    tree_pair=.65,kernel_overlay=.6505,plain_overlay=.651,v37_primary=.652)
        f=pd.DataFrame([dict(zip(search.KEYS,k),active_query_views=5,combined_changed=.8,**data)
                        for k in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
                             folds=15,wins=15,draws=2000)
                        for s in search.SEEDS for c,g in (("v27_primary",.002),("kernel_overlay",.0015),("plain_overlay",.001))])
        d=pd.DataFrame([dict(domain=f"{c}={v}",active_query_views=5,combined_changed=.8,
                            gain_over_plain=.009,gain_over_control=.01,
                            **{k:data[k] for k in model.SCORES}) for c in panel.DOMAINS for v in (0,1)])
        sr=pd.DataFrame([dict(zip(search.KEYS,k),view=view,kernel_control=.61,tree_plain=.62,
                              tree_gap=.62,tree_pair=.63,**dict(zip(DRIFTS,[.2,.15,.15,.1])))
                         for k in sorted(EXPECTED) for view in panel.VIEWS[1:]])
        r=gate(f,b,d,sr,True,"screen",2000)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        b.loc[0,"lower"]=-.0001
        self.assertFalse(gate(f,b,d,sr,True,"screen",2000)["screen_ready"])
        b.loc[0,"lower"]=.0001
        sr.loc[sr.view.eq(panel.HELD_VIEW),"tree_pair"]=.60
        self.assertFalse(gate(f,b,d,sr,True,"screen",2000)["screen_ready"])
        with self.assertRaises(ValueError):
            gate(f,b,d,sr.iloc[:-1],True,"screen",2000)
        b.loc[0,"gain"]=.05
        with self.assertRaises(ValueError):
            gate(f,b,d,sr,True,"screen",2000)

    def test_complete_synthetic_screen_and_smoke(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            rng=np.random.default_rng(373)
            flags=pd.DataFrame({k:rng.random(len(p))<.5 for k in panel.DOMAINS},index=p.index)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            for mode,n,domains,paired in (("smoke",2,0,0),("screen",30,6,6)):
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

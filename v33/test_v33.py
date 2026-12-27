"""Synthetic tests using the repository's actual fast polynomial kernel solver.

The pinned proprietary competition input and downloaded public model script
are not needed for these tests; a simple feature/preprocessing stub is used.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from v20 import search
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from v32 import panel
from v32.test_v32 import fake_views
from . import model
from .__main__ import COLUMNS,DOMAIN_COLS,evaluate,gate


class ClinicalStub:
    @staticmethod
    def select_usable_c3(x):
        return [k for k in x if x[k].nunique()>1]

    @staticmethod
    def prep_fit(x):
        return x.median(),x.std().clip(lower=.01)

    @staticmethod
    def prep_apply(state,x):
        mu,sd=state
        return (x.fillna(mu)-mu).to_numpy()/sd.to_numpy()

    @staticmethod
    def probit_rank(x):
        return norm.ppf((pd.Series(x).rank().to_numpy()-.5)/len(x))


class V33Tests(unittest.TestCase):
    def test_thinning_and_source_only(self):
        ids=pd.Index([str(i) for i in range(100)],name=panel.ID)
        views=fake_views(ids)
        with threadpool_limits(limits=1):
            a,info=model.trajectory_blocks(views,ids[:80],ids[80:])
            other={k:panel.Series(s.days.copy(),s.values.copy()) for k,s in views.items()}
            for s in other.values():
                s.days.loc[ids[80]]=np.nan
                s.values.loc[ids[80]]=np.nan
            b,info2=model.trajectory_blocks(other,ids[:80],ids[80:])
        self.assertEqual(info["markers"],7)
        self.assertEqual(info["names"],info2["names"])
        for k in a:
            if k.endswith("_fit"):
                np.testing.assert_array_equal(a[k],b[k])
            else:
                np.testing.assert_array_equal(a[k][1:],b[k][1:])
        for c in panel.FIELDS:
            t=model.thin(views[c])
            self.assertTrue(t.values.notna().sum(1).le(1).all())
            np.testing.assert_array_equal(t.days.max(1),views[c].days.max(1))
            d=info["diagnostics"][c]
            self.assertGreaterEqual(d["mean_slope_variance_thinned"]+1e-8,d["mean_slope_variance_query"])
        with self.assertRaises(ValueError):
            model.trajectory_blocks(views,ids[:80],ids[79:])

    def test_zero_residual_preserves_incumbent(self):
        idx=pd.Index(["a","b","c","d"])
        a=pd.Series([.3,.7,.4,.4],index=idx)
        h=pd.Series([.7,.2,.9,.1],index=idx)
        pd.testing.assert_series_equal(model.correction(a,h,h),a.rank(pct=True))
        with self.assertRaises(ValueError):
            model.correction(a,h,h.iloc[::-1])

    def test_fit_matched_kernel_controls(self):
        from probit_tuning import fit_kernel_arrays
        rng=np.random.default_rng(333)
        ids=pd.Index([str(i) for i in range(100)],name=panel.ID)
        x=pd.DataFrame(rng.normal(size=(100,9)),index=ids)
        y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=rng.integers(100,1800,80),
                           PROGRESS=rng.integers(0,2,80)),index=ids[:80])
        calls=[]
        def checked(a,p,b,index,penalties):
            calls.append((a.shape,b.shape,p.index.copy(),index.copy()))
            if len(calls)>1:
                np.testing.assert_array_equal(a[:,:9],x.loc[y.index].sub(x.loc[y.index].median()).div(x.loc[y.index].std()).to_numpy())
                np.testing.assert_array_equal(b[:20,:9],b[20:,:9])
            return fit_kernel_arrays(a,p,b,index,penalties)
        with threadpool_limits(limits=1):
            z,info=model.fit(ClinicalStub,x,fake_views(ids),y,ids[80:],checked)
        self.assertEqual(list(z),list(model.SCORES))
        self.assertTrue(z.apply(lambda c:c.between(0,1)).all().all())
        self.assertEqual([r[:2] for r in calls],[((80,9),(20,9)),((80,23),(40,23)),((80,23),(40,23))])
        for _,_,train,_ in calls:
            self.assertTrue(train.equals(y.index))
        self.assertEqual(info["markers"],7)

    def test_gate_requires_increment_and_intervals(self):
        data={c:.64 for c in COLUMNS}
        data.update(v27_primary=.65,ordinary_corrected=.6505,v33_primary=.652,
                    kernel_control=.64,kernel_ordinary=.641,kernel_latent=.65,
                    ordinary_thinned=.63,latent_thinned=.635)
        f=pd.DataFrame([dict(zip(search.KEYS,k),markers=7,**data) for k in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
            folds=15,wins=15,draws=2000) for s in search.SEEDS
            for c,g in (("v27_primary",.002),("ordinary_corrected",.0015))])
        d=pd.DataFrame([dict(domain=f"{k}={v}",markers=7,gain=.009,gain_over_control=.01,
                             **{s:data[s] for s in model.SCORES}) for k in panel.DOMAINS for v in (0,1)])
        r=gate(f,b,d,True,"screen",2000)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        b.loc[0,"lower"]=-.001
        self.assertFalse(gate(f,b,d,True,"screen",2000)["screen_ready"])
        b.loc[0,"gain"]=.01
        with self.assertRaises(ValueError):
            gate(f,b,d,True,"screen",2000)

    def test_complete_synthetic_screen_and_smoke(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            rng=np.random.default_rng(330)
            x=pd.DataFrame(rng.normal(size=(len(p),8)),index=p.index)
            flags=pd.DataFrame({c:rng.random(len(p))<.5 for c in panel.DOMAINS},index=p.index)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            views=fake_views(p.index)
            for mode,n,domains,paired in (("smoke",2,0,0),("screen",30,6,4)):
                dest=root/mode;dest.mkdir()
                r=evaluate(ClinicalStub,p,exact,flags,x,views,dest,mode,2000)
                self.assertEqual(r["folds"],n)
                self.assertFalse(r["promote"])
                self.assertTrue(r["checks"]["repeatability"])
                self.assertTrue(r["checks"]["trajectory_support"])
                self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),domains)
                self.assertEqual(len(pd.read_csv(dest/"paired.csv")),paired)
                self.assertEqual(len(pd.read_csv(dest/"head_paired.csv")),paired)
                oof=pd.read_csv(dest/"oof.csv")
                self.assertFalse(oof.duplicated(["split","seed",panel.ID]).any())
                if mode=="screen":
                    self.assertEqual(len(oof),len(p)*6)


if __name__=="__main__":
    unittest.main()

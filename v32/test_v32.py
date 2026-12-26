"""Synthetic tests: windows, fit-only Gaussian posterior, full fixed screen."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import features as engine
from v20 import search
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from . import panel,model
from .__main__ import evaluate,gate,COLUMNS


def fake_views(ids):
    rng=np.random.default_rng(32019);n=len(ids);out={}
    for i,c in enumerate(panel.FIELDS):
        t=np.broadcast_to(np.array([0.,28.,84.]),(n,3)).copy()
        t[:,1]+=rng.integers(-6,7,n)
        t[:,2]+=rng.integers(-6,7,n)
        a=rng.normal(0,1,n);b=rng.normal(0,.7,n)
        y=50+5*(a[:,None]+b[:,None]*(t/99-.5)+rng.normal(0,.2,(n,3)))
        if c=="ECOG":
            y=np.clip(np.round(2+(y-50)/5),0,4)
        missing=rng.random((n,3))<.12
        t[missing]=np.nan;y[missing]=np.nan
        out[c]=panel.Series(pd.DataFrame(t,index=ids),pd.DataFrame(y,index=ids))
    return out


class V32Tests(unittest.TestCase):
    def test_windows_cutoff_duplicates(self):
        ids=pd.Index(["a","b","c"],name=panel.ID)
        tabs={}
        for name,cols in panel.MARKERS.items():
            tabs[name]=pd.DataFrame(columns=[panel.ID,panel.DAYS[name],*cols])
        day=panel.DAYS["VS"]
        tabs["VS"]=pd.DataFrame({panel.ID:["a"]*8+["b"],day:[-1,0,0,0,23,33,80,84,28],
            **{c:[10,12,12,14,15,16,17,18,0] for c in panel.MARKERS["VS"]}})
        tabs["ECOG"]=pd.DataFrame({panel.ID:["a","b"],"ECOGDAY":[0,84],"ECOG":[99,2]})
        v=panel.trajectories(ids,tabs)
        np.testing.assert_array_equal(v["WEIGHT"].days.loc["a"],[0,23,84])
        np.testing.assert_array_equal(v["WEIGHT"].values.loc["a"],[13,15,18])
        self.assertTrue(v["WEIGHT"].values.loc["b"].isna().all())
        self.assertTrue(v["ECOG"].values.loc["a"].isna().all())
        self.assertEqual(v["ECOG"].values.loc["b",2],2)
        tabs["VS"].loc[0,day]=100
        with self.assertRaisesRegex(ValueError,"after day 99"):
            panel.trajectories(ids,tabs)

    def test_mixed_profile_posterior_and_query_independence(self):
        ids=pd.Index([str(i) for i in range(160)])
        series=fake_views(ids)["WEIGHT"]
        fit=series.take(ids[:120]);q=series.take(ids[120:])
        param,info=model.learn(fit)
        self.assertIsNotNone(param)
        param2,_=model.learn(fit)
        self.assertEqual(param,param2)
        ordinary,latent,unc=model.projected(q,param)
        self.assertTrue(np.isfinite(latent).all())
        t,y=q.days.copy(),q.values.copy()
        t.iloc[0]=np.nan;y.iloc[0]=np.nan
        t.iloc[1]=[0.,28.,84.];y.iloc[1]=[40.,50.,60.]
        t.iloc[2]=[np.nan,np.nan,84.];y.iloc[2]=[np.nan,np.nan,60.]
        o,l,u=model.projected(panel.Series(t,y),param)
        b0,b1=param["beta"]
        np.testing.assert_allclose(l[0],[b0+.5*b1,b1],atol=1e-12)
        np.testing.assert_array_equal(o[0],l[0])
        np.testing.assert_array_equal(l[3:],latent[3:])
        self.assertAlmostEqual(u[0],param["cov"][1][1])
        self.assertLess(u[1],u[2])
        self.assertLess(u[2],u[0])
        # Check the vectorized GLS profile against an independently
        # constructed observed-row covariance for each training patient.
        z,ys,valid=model.pack(fit,param["lo"],param["center"],param["hi"],param["scale"])
        theta=model.START;beta,d,v,loss=model.profile(theta,z,ys,valid,details=True)
        a=np.zeros((2,2));b=np.zeros(2);blocks=[]
        for zi,yi,m in zip(z,ys,valid):
            zz,yy=zi[m],yi[m]
            if not len(yy):continue
            cov=zz@d@zz.T+v*np.eye(len(yy));inv=np.linalg.inv(cov)
            a+=zz.T@inv@zz;b+=zz.T@inv@yy
            blocks.append((zz,yy,cov,inv))
        bb=np.linalg.solve(a,b)
        np.testing.assert_allclose(bb,beta,atol=1e-11)
        expected=.5*sum(np.linalg.slogdet(cov)[1]+(yy-zz@bb)@inv@(yy-zz@bb)
                        for zz,yy,cov,inv in blocks)/valid.sum()
        self.assertAlmostEqual(expected,loss,places=11)

    def test_support_empty_fit(self):
        ids=pd.Index(range(40))
        x=pd.DataFrame(np.nan,index=ids,columns=range(3))
        param,info=model.learn(panel.Series(x,x))
        self.assertIsNone(param);self.assertEqual(info["observed"],0)

    def test_gate(self):
        f=pd.DataFrame([dict(zip(search.KEYS,key),**dict(zip(COLUMNS,[.64,.65,.64,.66,.6505,.653])))
            for key in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
            folds=15,wins=15,draws=2000) for s in search.SEEDS
            for c,g in (("v27_primary",.003),("ordinary_blend",.0025))])
        d=pd.DataFrame([dict(domain=f"{k}={v}",ordinary=.60,latent=.61,gain=.01)
            for k in panel.DOMAINS for v in (0,1)])
        r=gate(f,b,d,True,2000,True)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        self.assertFalse(gate(f,b,d,True,2000,False)["screen_ready"])
        b.loc[0,"lower"]=-.001
        self.assertFalse(gate(f,b,d,True,2000,True)["screen_ready"])

    def test_full_synthetic_screen(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            raw,_,base,actual=panel.load(engine,root)
            self.assertTrue(raw[p.columns].equals(p))
            self.assertFalse({"USUBJID","PROGRESS","PROGRESSDAY","STUDYTYPE","THERAPY2"}.intersection(base))
            # Audit only, then synthetic trajectories with deliberate
            # patient heterogeneity and missing-day patterns.
            rng=np.random.default_rng(32)
            flags=pd.DataFrame({k:rng.random(len(p))<.5 for k in panel.DOMAINS},index=p.index)
            self.assertEqual(len(panel.report(actual,flags)),7*len(panel.FIELDS))
            views=fake_views(p.index)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            dest=root/"screen";dest.mkdir()
            r=evaluate(p,exact,flags,base,views,dest,2000)
            self.assertEqual(r["folds"],30);self.assertFalse(r["promote"])
            self.assertTrue(r["checks"]["trajectory_support"])
            self.assertTrue(r["checks"]["repeatability"])
            oof=pd.read_csv(dest/"oof.csv")
            self.assertEqual(len(oof),6*len(p))
            self.assertFalse(oof.duplicated(["split","seed",panel.ID]).any())
            self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),6)
            self.assertEqual(len(pd.read_csv(dest/"paired.csv")),4)
            with self.assertRaises(ValueError):
                model.fit(base,views,p,p.index[:3])


if __name__=="__main__":
    unittest.main()

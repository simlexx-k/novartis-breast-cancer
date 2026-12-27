import json
import unittest

import numpy as np
import pandas as pd

import v43_audit as v
from v39.test_v39 import cohort


def y(times,events,prefix="p"):
    return pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=np.asarray(times)+99,PROGRESS=events),
        index=pd.Index([f"{prefix}{i}" for i in range(len(times))],name=v.audit.ID))


def grid(p,jobs):
    return {k:pd.DataFrame({c:np.linspace(.1,.9,len(q)) if i%2==0 else np.linspace(.9,.1,len(q))
                            for i,c in enumerate(v.NAMES)},index=q) for k,a,q in jobs}


class V43Tests(unittest.TestCase):
    def test_reverse_km_hand_calculation_and_ties(self):
        # First time: progression removed first, censor 1/3. Then censor 1/2.
        p=y([1,1,2,3],[1,0,0,1])
        g=v.ReverseKM(p)
        a,r=g.predict([0,.5,1,1.5,2,3,4])
        np.testing.assert_allclose(a,[1,1,2/3,2/3,1/3,1/3,1/3])
        np.testing.assert_array_equal(r,[4,4,4,2,2,1,0])
        self.assertEqual(g.median(),2.)
        self.assertIsNone(v.ReverseKM(y([1,2],[1,1])).median())
        np.testing.assert_array_equal(v.ReverseKM(y([1,2],[0,0])).predict([1,2])[0],[.5,0.])

    def test_pair_conventions_and_weighted_mean(self):
        source=y(np.repeat([100,200,300,900],30),np.repeat([1,0,0,1],30),"a")
        query=y([100,100,250,850],[1,0,1,0],"b")
        x=pd.DataFrame({c:[.9,.2,.5,.7] for c in v.NAMES},index=query.index)
        rows,diags=v.job_rows(source,query,x,dict(scope="outer",split="x",seed=1,fold=1))
        f=pd.DataFrame(rows)
        self.assertEqual(f[f.metric.eq("harrell_all")].pairs.iloc[0],4)
        h=f[f.horizon.eq(730)].set_index("metric")
        self.assertEqual(h.loc["strict_supported","pairs"],3)
        self.assertAlmostEqual(h.loc["strict_supported","v27_primary"],2/3)
        # At 100, G=1, at 250, G=2/3. Two wins and one loss weighted 2.25.
        self.assertAlmostEqual(h.loc["ipcw_supported","v27_primary"],2/(2+2.25))
        self.assertAlmostEqual(h.loc["ipcw_cap10","v27_primary"],2/(2+2.25))
        self.assertFalse(next(d for d in diags if d["horizon"]==730)["stable"])

    def test_support_zero_and_overlap(self):
        source=y([10,20,30,40],[1,0,1,0],"a")
        query=y([100,200,300],[1,1,0],"b")
        x=pd.DataFrame({c:[.9,.6,.1] for c in v.NAMES},index=query.index)
        rows,d=v.job_rows(source,query,x,{})
        z=next(r for r in rows if r["horizon"]==730 and r["metric"]=="ipcw_supported")
        self.assertEqual(z["pairs"],0)
        self.assertTrue(np.isnan(z["v27_primary"]))
        self.assertTrue(all(r["coverage"]==0 and not r["stable"] for r in d))
        with self.assertRaises(ValueError):v.job_rows(query,query,x,{})

    def test_weight_cap_and_ess(self):
        # 75 censored at day 10, 25 events at day 1000: G=.25.
        source=y([10]*75+[1000]*25,[0]*75+[1]*25,"a")
        query=y([5,20,30,900],[1,1,1,0],"b")
        x=pd.DataFrame({c:[.9,.2,.8,.1] for c in v.NAMES},index=query.index)
        r,d=v.job_rows(source,query,x,{})
        z=next(z for z in d if z["horizon"]==730)
        self.assertEqual(z["supported_pairs"],6)
        self.assertAlmostEqual(z["weight_max"],16.)
        self.assertAlmostEqual(z["cap_fraction"],.5)
        self.assertGreater(z["capped_pair_ess_fraction"],z["pair_ess_fraction"])
        self.assertAlmostEqual(v.ess(np.ones(3)),3.)

    def test_floor_boundary_and_no_censoring(self):
        query=y([20,30,900],[1,1,0],"b")
        x=pd.DataFrame({c:[.9,.1,.8] for c in v.NAMES},index=query.index)
        p=y([10]*80+[1000]*20,[0]*80+[1]*20,"a")
        r,d=v.job_rows(p,query,x,{})
        z=next(z for z in d if z["horizon"]==730)
        self.assertEqual(z["supported_pairs"],3)
        self.assertAlmostEqual(z["weight_max"],25.)
        p=y([1000]*100,[1]*100,"a")
        r,d=v.job_rows(p,query,x,{})
        h=pd.DataFrame(r).query("horizon == 730").set_index("metric")
        self.assertEqual(h.loc["ipcw_supported","v27_primary"],
                         h.loc["strict_supported","v27_primary"])

    def test_source_estimate_independent_of_query_outcome(self):
        source=y([10,20,30,40],[1,0,1,0],"a")
        g=v.ReverseKM(source)
        t=np.arange(1,60)
        before=g.predict(t)
        query=y([10,20,30],[1,0,1],"b")
        query["PROGRESS"]=1-query.PROGRESS
        after=v.ReverseKM(source).predict(t)
        for a,b in zip(before,after):np.testing.assert_array_equal(a,b)

    def test_full_report_and_no_promotion(self):
        p,flags,_=cohort(210)
        jobs=list(v.base.jobs(p,"full"));domains=list(v.base.prior.holdouts(flags))
        r,d=v.evaluate(p,flags,jobs,domains,grid(p,jobs),grid(p,domains))
        self.assertEqual(d["outer_folds"],20)
        self.assertEqual(d["domain_holdouts"],6)
        self.assertEqual(len(r["followup.csv"]),35)
        self.assertEqual(len(r["domain_censor_shift.csv"]),15)
        self.assertEqual(len(r["weight_folds.csv"]),26*len(v.HORIZONS))
        self.assertEqual(len(r["metric_folds.csv"]),26*(1+4*len(v.HORIZONS)))
        self.assertTrue(d["checks"]["full_grid"])
        self.assertFalse(d["submission_ready"])
        self.assertFalse(d["promote"])
        json.dumps(d,allow_nan=False)


if __name__=="__main__":unittest.main()

import json
import unittest

import numpy as np
import pandas as pd
from v39.test_v39 import cohort
import v44_audit as v

def fixture(n=500):
    p,f,_=cohort(n)
    rng=np.random.default_rng(44)
    x=pd.DataFrame({k:rng.integers(1,10,n)/10 for k in v.HEADS},index=p.index)
    return p,f,x


class V44Tests(unittest.TestCase):
    def test_normalization_ties_and_strict_order(self):
        x=pd.DataFrame({"a":[.1,.2,.2,.7,.8,.9]},index=list("abcdef"))
        g=pd.Series([False]*3+[True]*3,index=x.index)
        z=v.normalize(x,g)
        a=np.array([0,0,1,3,3,4]);b=np.array([1,2,2,4,5,5])
        np.testing.assert_array_equal(v.audit.metrics.credits(a,b,x.a),v.audit.metrics.credits(a,b,z.a))
        np.testing.assert_allclose(z.a,[1/3,2.5/3,2.5/3,1/3,2/3,1])
        # A cross-group comparison changes, while all within-group scores stay ordered.
        self.assertGreater(z.a.iloc[1],z.a.iloc[3])
        self.assertLess(x.a.iloc[1],x.a.iloc[3])

    def test_pair_partition_and_decomposition(self):
        p,f,x=fixture()
        rows,aggs,mix,sup=v.score_job(p,f,x,dict(scope="outer",split="s",seed=1,fold=1))
        r=pd.DataFrame(rows)
        for (axis,model),z in r.groupby(["axis","model"]):
            s=z.set_index("stratum")
            np.testing.assert_allclose(s.loc[["within","within0","within1"],"gain"],0.)
            n=s.loc["all","pairs"]
            self.assertEqual(sum(s.loc[k,"pairs"] for k in ("within0","within1","cross01","cross10")),n)
            self.assertAlmostEqual(s.loc["all","gain"],s.loc["cross","gain"]*s.loc["cross","share"])
        a=pd.DataFrame(aggs)
        np.testing.assert_array_equal(a.macro,a.normalized_macro)
        self.assertEqual(len(a),4*len(v.HEADS))
        c=pd.DataFrame(mix)
        self.assertTrue(c.pair_ess_fraction.between(0,1+1e-12).all())
        self.assertEqual(len(c),4*len(v.HEADS)*len(v.MIXES))

    def test_constant_axis_is_unsupported(self):
        p,f,x=fixture()
        f["monitored"]=False
        rows,aggs,mix,sup=v.score_job(p,f,x,{})
        self.assertFalse(next(r for r in sup if r["axis"]=="monitored")["supported"])
        self.assertFalse(any(r["axis"]=="monitored" for r in aggs))
        self.assertFalse(any(r["axis"]=="monitored" for r in mix))
        self.assertEqual(next(r for r in sup if r["axis"]=="monitored")["cross_pairs"],0)

    def test_random_control_row_order_invariance(self):
        p,f,x=fixture(31)
        a=v.random_partition(p.index);b=v.random_partition(p.index[::-1])
        pd.testing.assert_series_equal(a,b.loc[a.index])
        self.assertEqual(a.sum(),15)
        with self.assertRaises(ValueError):v.check_inputs(p,f.iloc[::-1],x)

    def test_composition_uses_fixed_pair_weights(self):
        p,f,x=fixture()
        _,_,mix,_=v.score_job(p,f,x,{})
        r=pd.DataFrame(mix)
        s=r[(r.axis=="monitored")&(r.target_group1==.25)&(r.model=="v27_primary")].iloc[0]
        i,j=v.base.search.pairs(p)
        g=f.monitored.to_numpy()
        weight=np.where(g,.25/g.mean(),.75/(1-g.mean()))
        c=v.audit.metrics.credits(i,j,x.v27_primary)
        self.assertAlmostEqual(s.pooled,np.average(c,weights=weight[i]*weight[j]))
        np.testing.assert_allclose(r[r.axis.eq("monitored")&r.model.eq("v27_primary")].macro,s.macro)

    def test_full_report_and_no_promotion(self):
        p,f,x=fixture()
        jobs=list(v.base.jobs(p,"full"));domains=list(v.base.prior.holdouts(f))
        def grid(j):return {k:x.loc[q] for k,a,q in j}
        r,d=v.evaluate(p,f,jobs,domains,grid(jobs),grid(domains))
        self.assertEqual(d["outer_folds"],20);self.assertEqual(d["domain_holdouts"],6)
        self.assertEqual(d["outer_real_axis_cases"],60)
        self.assertEqual(len(r["support.csv"]),26*4)
        self.assertEqual(len(r["pair_folds.csv"]),26*4*len(v.HEADS)*7)
        # Explicit min/max must match each fixed mixture summary, retaining
        # the public "axis" column on pandas 2.x and 3.x.
        ranges=r["composition_ranges.csv"]
        self.assertEqual(len(ranges),2*len(v.AXES)*(len(v.HEADS)-1))
        summary=r["composition_summary.csv"].query("scope == 'outer'")
        for row in ranges.itertuples(index=False):
            matched=summary[(summary.split==row.split)&(summary.axis==row.axis)&(summary.model==row.model)]
            self.assertEqual(len(matched),len(v.MIXES))
            for col in ("pooled_gain_over_v27","normalized_gain_over_v27"):
                self.assertAlmostEqual(getattr(row,col+"_min"),matched[col].min())
                self.assertAlmostEqual(getattr(row,col+"_max"),matched[col].max())
        self.assertFalse(d["submission_ready"]);self.assertFalse(d["promote"])
        self.assertTrue(d["within_group_order_invariant"])
        json.dumps(d,allow_nan=False)


if __name__=="__main__":unittest.main()

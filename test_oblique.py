"""Small independent checks for survival splits, ranking and therapy history."""
import unittest

import numpy as np
import pandas as pd

from features import ID
from oblique import cox_step, forest_risk, leaf_risk, logrank, risk_sets, treatment_history
from oblique_report import recipes


class ObliqueTests(unittest.TestCase):
    def setUp(self):
        self.t = np.array([1700, 1200, 1000, 700, 700, 700, 401, 307, 110])
        self.e = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1], float)
        self.x = np.random.default_rng(44).normal(size=(len(self.t),3))

    def test_direction_and_ties(self):
        ends, d = risk_sets(self.t, self.e)
        np.testing.assert_array_equal(ends, [1,2,5,8])
        np.testing.assert_array_equal(d, [1,1,2,1])
        gradient, info = np.zeros(3), np.zeros((3,3))
        for i in np.flatnonzero(self.e):
            risk = self.x[self.t >= self.t[i]]
            gradient += self.x[i] - risk.mean(axis=0)
            info += np.cov(risk.T, bias=True)
        expected = np.linalg.solve(info + .25*self.e.sum()*np.eye(3), gradient)
        np.testing.assert_allclose(cox_step(self.x,self.e,ends,d),expected)

    def test_logrank(self):
        ends,d = risk_sets(self.t,self.e)
        left = self.x[:,0] > 0
        num,den = 0.,0.
        for day in set(self.t[self.e==1]):
            observed = (self.t == day) & (self.e == 1)
            risk = self.t >= day
            n,k = risk.sum(), observed.sum()
            a = (risk & left).sum()
            num += (observed & left).sum() - a*k/n
            den += a*(n-a)*k*(n-k)/(n*n*(n-1))
        stats = logrank(np.column_stack([left,~left,np.zeros_like(left)]),self.e,ends,d)
        np.testing.assert_allclose(stats,[num*num/den,num*num/den,0.])

    def test_leaf_area(self):
        ends,d = risk_sets(self.t,self.e)
        area = 110 + (700-110)*8/9 + (1000-700)*8/9*4/6 + 95*8/9*4/6*2/3
        self.assertAlmostEqual(leaf_risk(self.t,ends,d),-area)
        self.assertEqual(leaf_risk(self.t,*risk_sets(self.t,np.zeros_like(self.e))),-1095.)

    def test_query_independence_and_risk_direction(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(360,7))
        t = np.round(500*np.exp(-.7*x[:,0]))
        q = rng.normal(size=(20,7))
        q[0,0], q[1,0] = 3, -3
        risks = forest_risk(x,t,np.ones(len(x)),q,trees=10)
        self.assertGreater(risks[0],risks[1])
        for i in [0,1,8]:
            alone = forest_risk(x,t,np.ones(len(x)),q[[i]],trees=10)
            self.assertAlmostEqual(alone[0], risks[i])
        with self.assertRaises(ValueError):
            forest_risk(x,-t,np.ones(len(x)),q,trees=1)

    def test_history(self):
        ids = pd.Index(["a","b","c","d"],name=ID)
        m = pd.DataFrame({ID:["a","a","b","d"],"PTMEDNAM":[2,4,5,1],"PTMEDSET":[1,1,2,2],
                          "PTMEDSTARTDAY":[-500,-100,-90,-5],"PTMEDENDDAY":[-200,12,-10,-30],
                          "PTMEDREAS":[1,2,np.nan,1],"PTMEDBRESP":[4,np.nan,np.nan,4]})
        h = treatment_history(m,ids)
        pd.testing.assert_frame_equal(h,treatment_history(m.iloc[::-1],ids))
        self.assertEqual(h.loc["a","hx_signal_fraction"],.5)
        self.assertEqual(h.loc["a","hx_last_signal"],0)
        self.assertEqual(h.loc["a","hx_repeat_signal"],0)
        self.assertAlmostEqual(h.loc["a","hx_last_duration"],np.log1p(112))
        self.assertTrue(h.loc[["b","c"],"hx_signal_fraction"].isna().all())
        self.assertEqual(h.loc["c","hx_recent_starts"],0)
        self.assertTrue(np.isnan(h.loc["d","hx_last_duration"]))
        self.assertEqual(h.loc["d","hx_short_signal"],0)
        self.assertEqual(treatment_history(m.iloc[:0],ids).shape,h.shape)
        with self.assertRaises(ValueError):
            treatment_history(m.assign(PTMEDENDDAY=100),ids)

    def test_invalid_prediction(self):
        frame = pd.DataFrame(dict(probit=[.6],combined=[.5],forest=[.3],history=[.2],enhanced=[.8]))
        self.assertAlmostEqual(recipes(frame).joint.iloc[0],.68)
        with self.assertRaises(ValueError):
            recipes(frame.assign(forest=np.nan))

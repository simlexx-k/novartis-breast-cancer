"""Clinical transfer feature, survival fitting and study routing checks."""
import unittest

import numpy as np
import pandas as pd

from domain import (PANEL, DOMAINS, apply_domain_trial, fit_panel, scheduled,
                    stability, transform, trial_blend)
from features import ID


class DomainTests(unittest.TestCase):
    def test_visit_selection(self):
        raw = pd.DataFrame({ID: ["A"]*11+["B"], "day":[-4,1,14,26,30,56,64,84,84,99,np.nan,25]})
        kept = scheduled(raw,"day")
        self.assertEqual(kept.day.tolist(),[1,26,84,84,25])
        self.assertEqual(kept[ID].tolist(),["A","A","A","A","B"])
        pd.testing.assert_frame_equal(kept,scheduled(kept,"day"))

    def test_transform_uses_fitting_distribution(self):
        x = pd.DataFrame({"p_age":np.arange(60.),"p_grade":1.,"irrelevant":np.arange(60)})
        query = pd.DataFrame({"p_age":[22., np.nan]})
        names,train,one = transform(x,query)
        names2,train2,two = transform(x,pd.concat([query,pd.DataFrame({"p_age":[-1e9,1e9]})]))
        self.assertEqual(names.tolist(),["p_age"])
        np.testing.assert_array_equal(names,names2)
        np.testing.assert_array_equal(train,train2)
        np.testing.assert_allclose(one,two[:2])
        self.assertAlmostEqual(one[1,0],0)

    def test_direction_reversal(self):
        flag = np.arange(100)>=50
        time = np.tile(np.arange(50),2)+110
        a = (time-time.mean())/time.std()
        z = np.column_stack([a,np.where(flag,-a,a),flag])
        penalty, flips, _, support = stability(z,time,np.ones(len(z)),pd.DataFrame({"domain":flag}))
        np.testing.assert_array_equal(support,[1,1,0])
        np.testing.assert_array_equal(flips,[0,1,0])
        self.assertGreater(penalty[1],penalty[0])

    def test_model_independence_and_exclusions(self):
        rng = np.random.default_rng(38)
        x = pd.DataFrame(rng.normal(size=(150,len(PANEL))),columns=PANEL)
        p = pd.DataFrame(dict(PROGRESSDAY=rng.integers(100,1500,len(x)),PROGRESS=1))
        flags = pd.DataFrame(rng.integers(0,2,(150,3)).astype(bool),columns=DOMAINS)
        fit = lambda q: fit_panel(x.iloc[:120],p.iloc[:120],flags.iloc[:120],q)[0]
        valid = x.iloc[120:].copy()
        one = fit(valid)
        two = fit(valid.iloc[:5])
        np.testing.assert_allclose(one.iloc[:5],two,atol=1e-12)
        valid[["p_ther1","v_SYSBP_mean","q_SCORE2_mean"]] = np.nan
        np.testing.assert_allclose(one.core,fit(valid).core)
        with self.assertRaises(ValueError):
            fit(x.iloc[:5])

    def test_registry_unchanged(self):
        base = pd.Series([.5,.5,1.,1.])
        study = pd.Series([1,2,1,2])
        panel = pd.DataFrame({"core":[1.,0.]},index=[0,2])
        output = apply_domain_trial(base,study,panel,"core")
        np.testing.assert_allclose(output,[.625,.5,.875,1.])
        with self.assertRaises(ValueError):
            trial_blend(base,panel)
        with self.assertRaises(ValueError):
            apply_domain_trial(base,study,panel.iloc[::-1],"core")

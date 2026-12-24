"""Two-interval survival targets, trial weights and study isolation."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from probit import FAMILY_WEIGHTS
from transfer import rmst_targets, transfer_risk, trial_scores, RECIPES


class TransferTests(unittest.TestCase):
    def test_uncensored_integral(self):
        t = np.array([1., 365., 365., 701., 1095., 1200.])
        actual = rmst_targets(t, np.ones(len(t)))
        expected = np.column_stack([np.minimum(t, 365), np.clip(t-365, 0, 730)])
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_jackknife_with_censored_ties(self):
        t = np.array([4, 50, 50, 50, 90, 662, 702, 1100, 1500])
        e = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1])
        def integrate(mask):
            survival, curve = 1., []
            for day in range(1095):
                if day in t[mask]:
                    survival *= 1 - e[mask & (t == day)].sum() / (mask & (t >= day)).sum()
                curve.append(survival)
            return np.array([sum(curve[:365]),sum(curve[365:])])
        full = integrate(np.ones(len(t),bool))
        expected = [len(t)*full-(len(t)-1)*integrate(np.arange(len(t)) != k) for k in range(len(t))]
        np.testing.assert_allclose(rmst_targets(t,e),expected,atol=1e-8)
        with self.assertRaises(ValueError):
            rmst_targets(t[:-1], e[:-1])

    def test_trial_routing(self):
        m = SimpleNamespace(probit_rank=np.asarray, rank01=lambda x: pd.Series(x).rank(pct=True).to_numpy())
        study = pd.Series([1, 2, 1, 2, 1, 2])
        raw = pd.DataFrame({k: np.arange(6) for k in FAMILY_WEIGHTS})
        extra = pd.DataFrame({k:[3.,2.,1.] for k in ["cox","boost","early","late"]},index=[0,2,4])
        for recipe in RECIPES:
            result = transfer_risk(m, raw, study, extra, recipe)
            np.testing.assert_allclose(result[study==2], [1/3,2/3,1])
            expected = [1/3,2/3,1] if recipe=="probit" else [.8/3+.2,2/3,.8+.2/3]
            np.testing.assert_allclose(result[study==1],expected)
            changed = raw.copy()
            changed.loc[study==2] *= -1
            check = transfer_risk(m, changed, study, extra, recipe)
            pd.testing.assert_series_equal(result[study==1],check[study==1])
        with self.assertRaises(ValueError):
            trial_scores(result[study==1], extra.iloc[::-1])
        with self.assertRaises(ValueError):
            transfer_risk(m,raw,study,extra.iloc[:-1],"clocks")

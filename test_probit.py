"""Probit rank, ordering and repeated-patient validation checks."""
import importlib.util
import unittest

import numpy as np
import pandas as pd

from compare import paired_bootstrap
from peak_reference import SOURCE, load_probit
from probit import FAMILY_WEIGHTS, blend_probit, blend_studies, predict_families, probit_ranks
from probit_report import selection_scores


class ProbitChecks(unittest.TestCase):
    def test_missing_mismatched_and_leaking_predictions(self):
        x = pd.DataFrame({"x": [1., 2.]}, index=["x", "y"])
        with self.assertRaises(ValueError):
            predict_families(None, x, x, x.iloc[:1])
        with self.assertRaises(ValueError):
            blend_probit(x.x, x.x[::-1], .2)
        with self.assertRaises(ValueError):
            blend_probit(x.x, x.x * np.nan, .1)
        with self.assertRaises(ValueError):
            blend_probit(x.x, x.x, -1.)
        pd.testing.assert_series_equal(blend_probit(x.x, x.x, 0.), x.x)

    def test_selection_endpoints(self):
        frame = pd.DataFrame({"branch": ["trial", "trial", "registry"],
                              "scenario": ["registry", "dense", "registry"]})
        self.assertEqual(selection_scores(frame).index.tolist(), [1, 2])

    def test_paired_scenario_resampling(self):
        ids = pd.Index([str(i) for i in range(40)])
        p = pd.DataFrame(dict(STUDYTYPE=2, PROGRESS=1, PROGRESSDAY=np.arange(40) + 100), index=ids)
        rows = pd.DataFrame(dict(seed=42, fold=1, baseline=p.PROGRESSDAY, hybrid=-p.PROGRESSDAY))
        data = pd.concat([rows.assign(scenario="all"), rows.iloc[:30].assign(scenario="subset")])
        groups = {"all": ids, "subset": ids[:30]}
        gain, bounds = paired_bootstrap(p, data, draws=50, cohorts=groups)
        self.assertEqual(gain, 1.)
        np.testing.assert_array_equal(bounds, [1., 1.])
        with self.assertRaises(ValueError):
            paired_bootstrap(p, data.iloc[1:], draws=10, cohorts=groups)


@unittest.skipUnless(SOURCE.exists() and importlib.util.find_spec("torch"), "Requires pinned V13 and Torch")
class ProbitSourceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_probit()

    def test_public_probit_transform(self):
        x = np.array([7., 4., 4., 0., 9.])
        from scipy.stats import norm
        np.testing.assert_allclose(self.module.probit_rank(x), norm.ppf([.7, .4, .4, .1, .9]))
        np.testing.assert_allclose(self.module.probit_rank([2., 2., 1.]), [1/3, 1/3, -1/6])
        self.assertAlmostEqual(sum(FAMILY_WEIGHTS.values()), 1.)
        raw = pd.DataFrame({k: x for k in FAMILY_WEIGHTS})
        np.testing.assert_allclose(probit_ranks(self.module, raw), [.8, .5, .5, .2, 1.])

    def test_studies_independent(self):
        base = pd.Series([.3, .7, .1, .8, .4, .5])
        study = pd.Series([1, 1, 2, 1, 2, 2])
        raw = pd.DataFrame({k: -base for k in FAMILY_WEIGHTS})
        result = blend_studies(self.module, base, raw, study, .2, 0.)
        pd.testing.assert_series_equal(result[study == 2], base[study == 2])
        np.testing.assert_allclose(result[study == 1], [.8/3+.2, 2/3, .8+.2/3])
        raw.loc[study == 2] = 4000.
        pd.testing.assert_series_equal(blend_studies(self.module, base, raw, study, .2, 0.), result)

"""PFN input and scoring contracts without fetching model weights."""
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from pfn import pfn_blend, pfn_predict


class PFNTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"x": [2., 1., 3.], "constant": [0., 0., 0.]},
                                  index=["a", "b", "c"])
        self.patients = pd.DataFrame({"PROGRESSDAY": [100, 460, 465], "PROGRESS": [1, 0, 1]},
                                     index=self.train.index)
        self.query = pd.DataFrame({"constant": [9., 0.], "x": [5., 4.]}, index=["d", "e"])

    def test_context_and_direction(self):
        model = Mock()
        dist = model.predict_event_distribution.return_value
        dist.median.return_value.detach.return_value.cpu.return_value.numpy.return_value = np.array([2., 3.])
        dist.rmst.return_value.detach.return_value.cpu.return_value.numpy.return_value = np.array([7., 9.])
        result = pfn_predict(model, self.train, self.patients, self.query)
        fit = model.fit.call_args.kwargs
        np.testing.assert_array_equal(fit["T"], [1., 361., 366.])
        np.testing.assert_array_equal(fit["delta"], [1., 0., 1.])
        np.testing.assert_array_equal(fit["X"], [[2.], [1.], [3.]])
        np.testing.assert_array_equal(model.predict_event_distribution.call_args.args[0], [[5.], [4.]])
        self.assertTrue(result.index.equals(self.query.index))
        np.testing.assert_array_equal(result.to_numpy(), [[-2., -7.], [-3., -9.]])

    def test_context_excludes_query_and_invalid_times(self):
        model = Mock()
        with self.assertRaises(ValueError):
            pfn_predict(model, self.train, self.patients, self.train.iloc[:1])
        with self.assertRaises(ValueError):
            pfn_predict(model, self.train, self.patients.iloc[::-1], self.query)
        self.patients.loc["a", "PROGRESSDAY"] = 99
        with self.assertRaises(ValueError):
            pfn_predict(model, self.train, self.patients, self.query)
        model.fit.assert_not_called()

    def test_rank_blend_independent_by_study(self):
        risk = pd.DataFrame({"median": [-5., -2., -8., -10.], "rmst": [-5., -2., -8., -8.]})
        base = pd.Series([.25, .5, .75, 1.])
        study = pd.Series([1, 1, 2, 2])
        scores = pfn_blend(base, risk, study, weight=.25)
        np.testing.assert_allclose(scores, .75 * base + .25 * np.array([.5, 1., .875, .625]))
        np.testing.assert_allclose(pfn_blend(base, risk, study, weight=.10),
                                   .90 * base + .10 * np.array([.5, 1., .875, .625]))
        with self.assertRaises(ValueError):
            pfn_blend(base, risk, study, weight=1.1)
        with self.assertRaises(ValueError):
            pfn_blend(base, risk, study.iloc[::-1], weight=.1)
        risk.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pfn_blend(base, risk, study, weight=.1)

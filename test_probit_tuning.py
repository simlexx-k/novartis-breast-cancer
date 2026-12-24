"""Controls for regularization, resampling and matched Probit comparisons."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from features import ID
from peak_reference import SOURCE, load_probit
from probit import FAMILY_WEIGHTS, REFIT_SEEDS, probit_ranks
from probit_tuning import bagged_kernels, kernel_path, tuned_ranks, tuned_submission
from probit_tuning_experiment import AFT_SHARES, PENALTIES, select_grid
from probit_tuning_report import combine


class ProbitTuningChecks(unittest.TestCase):
    def test_grid_excludes_repeat_seeds(self):
        grid = pd.DataFrame([
            dict(seed=s, fold=f, solver="torch" if l2 == 0 else "scipy", l2=l2 or .015,
                 aft=aft, c=.65 + .01 * aft - l2)
            for s in (42, 137, 2026) for f in range(1, 6)
            for l2 in (0., *PENALTIES) for aft in AFT_SHARES])
        self.assertEqual(select_grid(grid), ("torch", .015, .4))
        for bad in [grid.iloc[:-1], grid.replace({"seed": {42: 713}}),
                    grid.replace({"fold": {5: 4}})]:
            with self.assertRaises(ValueError):
                select_grid(bad)

    def test_subgroups_reuse_registry_scores(self):
        rows = pd.DataFrame({ID: ["a", "b", "a"], "split": "original",
                             "seed": 42, "fold": 1, "scenario": ["registry", "registry", "dense"],
                             "baseline": .1, "reweighted": .1, "bagged": .1})
        aft = rows.iloc[:2].assign(aft12=[.5, 1.], aft12_weighted=[1., .5])
        result = combine(rows, aft.iloc[::-1])
        np.testing.assert_equal(result.aft12.to_numpy(), [.5, 1., .5])
        with self.assertRaises(ValueError):
            combine(rows, aft.iloc[1:])


@unittest.skipUnless(SOURCE.exists() and importlib.util.find_spec("torch"), "Requires pinned V13 and Torch")
class ProbitKernelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_probit()
        rng = np.random.default_rng(123)
        cls.x = pd.DataFrame(rng.normal(size=(80, 6)), columns=list("abcdef"))
        cls.query = pd.DataFrame(rng.normal(size=(10, 6)), columns=cls.x.columns, index=range(80, 90))
        cls.p = pd.DataFrame(dict(PROGRESSDAY=np.repeat(np.arange(100, 140), 2),
                                  PROGRESS=np.tile([1, 0], 40)))

    def test_kernel_objective_agrees_with_v13(self):
        path = kernel_path(self.m, self.x, self.p, self.query, [.015, .045])
        for name, alpha in (("kernel", 0.), ("gap", .35)):
            estimator = self.m.Poly2KernelPairwise(alpha=alpha)
            estimator.fit(self.x, self.p.PROGRESSDAY, self.p.PROGRESS)
            ref = estimator.predict(self.query)
            self.assertGreater(np.corrcoef(ref, path[.015][name])[0, 1], .999)
            self.assertLess(path[.045][name].std(), path[.015][name].std())
        with self.assertRaises(ValueError):
            kernel_path(self.m, self.x, self.p, self.x[:2], [.015])
        with self.assertRaises(ValueError):
            kernel_path(self.m, self.x, self.p.assign(PROGRESS=0), self.query, [.015])

    def test_each_training_patient_in_four_inner_fits(self):
        ids = []
        def record(module, train, patients, query, penalties):
            self.assertTrue(train.index.equals(patients.index))
            self.assertTrue(query.index.intersection(train.index).empty)
            ids.extend(train.index)
            return {.015: query}
        with patch("probit_tuning.kernel_path", side_effect=record):
            bags = bagged_kernels(self.m, self.x, self.p, self.query, .015)
        self.assertEqual(len(bags), 5)
        np.testing.assert_array_equal(np.bincount(ids), np.full(len(self.x), 4))

    def test_weight_control_and_bag_alignment(self):
        raw = self.x.set_axis(list(FAMILY_WEIGHTS), axis=1)
        pd.testing.assert_series_equal(tuned_ranks(self.m, raw, .30), probit_ranks(self.m, raw))
        identical = raw[["kernel", "gap"]]
        pd.testing.assert_series_equal(tuned_ranks(self.m, raw, .30, [identical]), probit_ranks(self.m, raw))
        with self.assertRaises(ValueError):
            tuned_ranks(self.m, raw, .4, [identical.iloc[::-1]])

    def test_twelve_seed_submission_scores_studies_separately(self):
        raw = self.x.set_axis(list(FAMILY_WEIGHTS), axis=1)
        study = pd.Series(np.tile([1, 2], 40), index=raw.index)
        with patch("probit_tuning.probit_submission") as submit, \
                patch("probit_tuning.predict_families", return_value=raw) as fit:
            tuned_submission(None, self.m, "aft12_weighted", None)
            predict = submit.call_args.kwargs["predictor"]
            scores = predict(self.m, None, None, None, study)
            self.assertEqual(fit.call_args.kwargs["aft_seeds"], REFIT_SEEDS)
            self.assertEqual(len(REFIT_SEEDS), 12)
            for _, group in raw.groupby(study):
                expected = tuned_ranks(self.m, group, .4)
                pd.testing.assert_series_equal(scores.loc[group.index], expected)

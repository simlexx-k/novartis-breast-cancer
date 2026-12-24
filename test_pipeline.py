"""Run with python -m unittest -v after downloading the competition files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from features import ID, SHARED, TARGETS, load_split, read_table, visit_features
from models import cox_loss
from predict import make_submission
from ranking import comparable_pairs, pair_risk, panel_ranks, scale_panel
from validate import concordance, score


class SurvivalTests(unittest.TestCase):
    def test_pair_orientation_and_same_day_censoring(self):
        times = np.array([1, 2, 2, 2, 4])
        events = np.array([0, 1, 1, 0, 1])
        i, j = comparable_pairs(times, events)
        self.assertEqual(set(zip(i, j)), {(1, 3), (2, 3), (1, 4), (2, 4)})
        x = np.array([[0.], [1.], [1.], [-1.], [-1.]])
        for quadratic in (False, True):
            risk = pair_risk(x, x, times, events, quadratic=quadratic)
            self.assertTrue(np.all(risk[i] > risk[j]))

    def test_ranks_are_study_specific(self):
        predictions = pd.DataFrame({"x": [0., 1., 5., 4.], "y": [2., 3., 10., 10.]})
        study = pd.Series([2, 2, 1, 1])
        result = panel_ranks(predictions, study)
        np.testing.assert_allclose(result, [.5, 1., .875, .625])
        with self.assertRaises(ValueError):
            panel_ranks(predictions, study.iloc[::-1])

    def test_preprocessing_only_uses_fit_patients(self):
        fit = pd.DataFrame({"x": [1., 2., 3.], "empty": [np.nan] * 3})
        val = pd.DataFrame({"x": [np.nan, 1e6], "empty": [np.nan, 0.]})
        train, valid = scale_panel(fit, val)
        np.testing.assert_allclose(valid[0], train[1])
        np.testing.assert_allclose(valid[1], train[2])
        self.assertTrue(np.isfinite(valid).all())

    def test_direction_and_prediction_ties(self):
        args = ([1, 2, 3], [1, 1, 0])
        self.assertEqual(concordance(*args, [3, 2, 1]), 1)
        self.assertEqual(concordance(*args, [1, 2, 3]), 0)
        self.assertEqual(concordance(*args, [1, 1, 1]), .5)

    def test_time_ties_and_censoring(self):
        # Only two pairs count, both against the same-day censored case.
        self.assertEqual(concordance([1, 2, 2, 2], [0, 1, 1, 0], [8, 5, 1, 1]), .75)
        with self.assertRaises(ValueError):
            concordance([1, 2], [0, 1], [2, 1])

    def test_equal_domain_weights(self):
        p = pd.DataFrame(dict(STUDYTYPE=[1, 1, 2, 2, 2], PROGRESSDAY=[1, 2, 1, 2, 3],
                              PROGRESS=[1, 1, 1, 1, 1]))
        self.assertEqual(score(p, pd.Series([10, 2, 1, 3, 5])), .5)

    def test_breslow_ties_and_gradient(self):
        x = np.array([[1., 3.], [1., 2.], [2., 2.], [3., 1.], [2., 3.]])
        obj = cox_loss(x, np.array([1, 2, 2, 2, 3]), np.array([1, 1, 1, 0, 0]), .2)
        self.assertAlmostEqual(obj(np.zeros(2))[0], (np.log(5) + 2*np.log(4))/3)
        error = check_grad(lambda b: obj(b)[0], lambda b: obj(b)[1], np.array([.2, -.1]))
        self.assertLess(error, 1e-6)


class FeatureTests(unittest.TestCase):
    def test_landmark(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "visits.csv"
            file.write_text("USUBJID,ECOGDAY,ECOG\nx,100,2\n")
            with self.assertRaisesRegex(ValueError, "after day 99"):
                read_table(file)

    def test_order_and_single_visit(self):
        data = pd.DataFrame({ID: ["a", "b", "a"], "ECOGDAY": [99, 20, 0], "ECOG": [2, 1, 0]})
        result = visit_features("ECOG", data)
        self.assertEqual(result.loc["a", "ECOG_change"], 2)
        self.assertTrue(np.isnan(result.loc["b", "ECOG_change"]))

    def test_same_day_measurements(self):
        data = pd.DataFrame({ID: ["a", "a"], "ECOGDAY": [5, 5], "ECOG": [2, 0]})
        result = visit_features("ECOG", data)
        self.assertEqual(result.loc["a", "ECOG_first"], 1)
        self.assertTrue(np.isnan(result.loc["a", "ECOG_change"]))

    def test_schema(self):
        a, x = load_split("data/raw", "train")
        b, y = load_split("data/raw", "test")
        self.assertTrue(x.columns.equals(y.columns))
        self.assertTrue(x.index.equals(a.index) and y.index.equals(b.index))
        self.assertFalse(set([ID, "STUDYTYPE", *TARGETS]).intersection(x.columns))
        self.assertTrue(set(SHARED).issubset(x.columns))
        self.assertFalse(x.columns.str.startswith(("QRSINTERV", "PRINTERV")).any())
        self.assertTrue(x.columns.is_unique)
        self.assertFalse(np.isinf(x.to_numpy()).any())

    def test_changed_test_cohort(self):
        # Exercise the hidden-test contract with a smaller cohort and reversed template.
        source = Path("data/raw").resolve()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part in ["train", "train.csv"]:
                (root / part).symlink_to(source / part)
            (root / "test").mkdir()
            patients = read_table(source / "test.csv").iloc[1:].copy()
            patients.to_csv(root / "test.csv", index=False)
            for file in (source / "test").glob("*.csv"):
                t = read_table(file)
                t[t[ID].isin(patients[ID])].to_csv(root / "test" / file.name, index=False)
            template = patients[[ID]].iloc[::-1].assign(prediction=0.)
            template.to_csv(root / "sample_submission.csv", index=False)
            make_submission(root, root / "submission.csv")
            result = read_table(root / "submission.csv")
            self.assertEqual(result[ID].tolist(), template[ID].tolist())
            self.assertTrue(np.isfinite(result.prediction).all())

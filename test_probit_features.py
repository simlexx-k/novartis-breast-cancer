"""Check history intervals, longitudinal features and original-only selection."""
import unittest

import numpy as np
import pandas as pd

from features import ID
from probit import predict_families
from probit_feature_experiment import select_variant
from probit_features import burden_features, change_features, feature_kernels, history_features


class ClinicalFeatureTests(unittest.TestCase):
    def test_overlapping_truncated_and_reversed_courses(self):
        ids = pd.Index(["a", "b", "c"], name=ID)
        med = pd.DataFrame({
            ID: ["a"] * 6 + ["b"], "PTMEDNAM": [2, 5, 2, 2, 5, 5, 2],
            "PTMEDSTARTDAY": [-900, -700, -650, -430, -180, -150, -10],
            "PTMEDENDDAY": [-600, -500, -640, 10, -200, np.nan, -5],
            "PTMEDREAS": [2, 2, 2, 2, 2, 2, 1], "PTMEDBRESP": [np.nan] * 7})
        radio = pd.DataFrame({ID: ["b"], "RADIOENDDAY": [41], "RADIOSET": [3]})
        surgery = pd.DataFrame({ID: ["a"], "SURGERYDAY": [-20], "SURGERYRESIDIS": [99]})
        result = history_features(med, radio, surgery, ids)
        np.testing.assert_allclose(result.history_days, [660, 5, 0])
        np.testing.assert_allclose(result.history_classes, [2, 1, 0])
        np.testing.assert_allclose(result.history_gaps, [1, 0, 0])
        self.assertEqual(result.loc["a", "history_surgery_residual"], 0)
        self.assertAlmostEqual(result.loc["b", "history_signal_2"], 365 / (365 + 104))
        pd.testing.assert_frame_equal(result, history_features(med.iloc[::-1], radio, surgery, ids))
        with self.assertRaises(ValueError):
            history_features(med.assign(PTMEDENDDAY=100), radio, surgery, ids)

    def test_daily_medians_and_missing_windows(self):
        x = pd.DataFrame({"p_nmeta": [3, 2]}, index=pd.Index(["a", "b"], name=ID))
        vs = pd.DataFrame({ID: ["a"] * 5 + ["b"], "VSTESTDAY": [0, 0, 14, 38, 56, 80],
                           "WEIGHT": [96, 104, 100, 50, 90, 80],
                           "HRTRATE": [60, 80, 90, 130, 95, 88], "SYSBP": 100.})
        ecog = pd.DataFrame({ID: ["a", "a"], "ECOGDAY": [10, 99], "ECOG": [1, 2]})
        frame = change_features(vs, ecog, x)
        self.assertAlmostEqual(frame.loc["a", "changes_loss_sites"], .3)
        self.assertAlmostEqual(frame.loc["a", "changes_ratio"], .15)
        self.assertEqual(frame.loc["a", "changes_ecog_sites"], 3)
        self.assertTrue(frame.loc["b"].isna().all())
        with self.assertRaises(ValueError):
            change_features(vs.assign(VSTESTDAY=100), ecog, x)

    def test_burden_preserves_unknown_pathology_and_ignores_outcomes(self):
        x = pd.DataFrame(dict(p_nmeta=[3, 1], p_high_grade=[1., np.nan], p_pr_neg=[0, 1],
                              p_recurrent=[1, 1], p_recency_rec_dx_1095=[.5, .1],
                              m_recency_end_365=[.7, .1], m_reas_prog=[2, 0], p_visceral_cnt=[1, 0]))
        result = burden_features(x)
        self.assertTrue(np.isnan(result.burden_grade.iloc[1]))
        self.assertEqual(result.burden_progression.iloc[0], 3)
        pd.testing.assert_frame_equal(result, burden_features(x.assign(PROGRESS=1, PROGRESSDAY=500)))
        with self.assertRaises(ValueError):
            next(feature_kernels(None, x, x, x.iloc[:1], ["burden"]))

    def test_repeat_scores_cannot_choose_features(self):
        rows = pd.DataFrame([dict(seed=s, fold=f, split="original", scenario="registry",
                                  history=.64, burden=.66, changes=.62, combined=.65)
                             for s in (42, 137, 2026) for f in range(1, 6)])
        more = rows.assign(split="repeat", combined=.99)
        self.assertEqual(select_variant(pd.concat([rows, more])), "burden")
        with self.assertRaises(ValueError):
            select_variant(rows.iloc[1:])

    def test_kernel_replacement_requires_aligned_rows(self):
        class Schema:
            @staticmethod
            def select_usable_c3(frame):
                return ["value"]

        train = pd.DataFrame(dict(value=[0, 1], PROGRESSDAY=[110, 130], PROGRESS=[1, 0]))
        query = pd.DataFrame(dict(value=[3, 4]), index=[2, 3])
        reversed_scores = pd.DataFrame(dict(kernel=[1, 2], gap=[1, 2]), index=[3, 2])
        with self.assertRaisesRegex(ValueError, "Misaligned Probit kernel"):
            predict_families(Schema, train, train, query, kernels=reversed_scores)

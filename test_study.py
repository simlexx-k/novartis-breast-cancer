"""Check study-specific ranking, censoring and sensitivity assumptions."""
import unittest

import numpy as np
import pandas as pd

from features import load_split, without_questionnaires
from models import blend
from predict import study_risk
from ranking import panel_ranks
from study import null_residual, shared_features, study_candidates
from study_experiment import scenarios


class StudyTests(unittest.TestCase):
    def setUp(self):
        columns = ["shared", "catboost", "xgboost", "linear", "quadratic", "horizon",
                   "aft", "core_pair", "core_cox", "core_forest"]
        self.raw = pd.DataFrame(np.random.default_rng(38).normal(size=(20, 10)), columns=columns)
        self.study = pd.Series([1, 2] * 10)

    def test_v1_reproduces_submitted_blend(self):
        clinical = self.raw[["linear", "quadratic", "horizon", "aft"]]
        expected = (blend(self.raw, self.study) + panel_ranks(clinical, self.study)) / 2
        actual = study_candidates(self.raw, self.study)
        np.testing.assert_array_equal(expected, actual.v1)

    def test_independent_study_ranks(self):
        mixed = study_candidates(self.raw, self.study)
        for group in (1, 2):
            mask = self.study.eq(group)
            single = study_candidates(self.raw.loc[mask], self.study[mask])
            pd.testing.assert_frame_equal(single, mixed.loc[mask])

    def test_production_routes_match_evaluated_blends(self):
        clinical = self.raw[["linear", "quadratic", "horizon", "aft"]]
        scores = study_risk(self.raw, clinical, self.study, study_specific=True)
        alternatives = study_candidates(self.raw, self.study)
        np.testing.assert_array_equal(study_risk(self.raw, clinical, self.study), alternatives.v1)
        for code, route in [(1, "clinical_heavy"), (2, "v1")]:
            keep = self.study.eq(code)
            np.testing.assert_array_equal(scores[keep], alternatives.loc[keep, route])
            isolated = study_risk(self.raw.loc[keep], clinical.loc[keep], self.study[keep],
                                  study_specific=True)
            pd.testing.assert_series_equal(scores[keep], isolated)
        self.assertTrue((scores[self.study == 1] != alternatives.v1[self.study == 1]).any())
        with self.assertRaises(ValueError):
            study_risk(self.raw, clinical, self.study.replace(1, 3))

    def test_reject_undefined_study_or_invalid_score(self):
        with self.assertRaises(ValueError):
            study_candidates(self.raw, self.study.replace(2, 99))
        with self.assertRaises(ValueError):
            study_candidates(self.raw, self.study.iloc[::-1])
        self.raw.loc[0, "core_pair"] = np.nan
        with self.assertRaises(ValueError):
            study_candidates(self.raw, self.study)

    def test_hazard_has_correct_risk_sets_at_ties(self):
        # At day 2 the risk set includes the censored patient as well as both events.
        time = np.array([4, 2, 2, 2, 1])
        event = np.array([1, 0, 1, 1, 0])
        actual = null_residual(time, event)
        np.testing.assert_allclose(actual, [-.5, -.5, .5, .5, 0.])

    def test_core_has_no_schedule_or_event_code_inputs(self):
        _, x = load_split("data/raw", "test")
        variants = dict(scenarios(without_questionnaires(x)))
        reference = shared_features(variants["registry"])
        for name in ["fixed_schedule", "no_codes"]:
            pd.testing.assert_frame_equal(shared_features(variants[name]), reference)
        self.assertFalse(reference.columns.str.contains("visits|_last_day|PROGRESS").any())

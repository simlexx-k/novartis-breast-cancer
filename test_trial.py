"""Tests for the two-study routing and trial sensitivity checks."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from features import ID
from trial_branch import TRIAL_WEIGHTS, opponent_risk, trial_adjustment, trial_risk
from trial_report import CHECKS, select
from trial_shift import shift_views
from trio_candidate import registry_adjustment, trio_blend


class TrialTests(unittest.TestCase):
    def test_recipe_uses_within_trial_ranks(self):
        parts = pd.DataFrame({"baseline": [9., 1., 1.], "trio": [0., 1., 8.],
                              "opponent": [1., 3., 2.], "pfn": [30., 20., 20.]})
        for weights in TRIAL_WEIGHTS.values():
            self.assertAlmostEqual(sum(weights), 1.)
        expected = (.4 * np.array([1., .5, .5]) + .4 * np.array([1., 2., 3.]) / 3
                    + .1 * np.array([1., 3., 2.]) / 3 + .1 * np.array([1., .5, .5]))
        np.testing.assert_allclose(trial_risk(parts, "combined"), expected)
        with self.assertRaises(ValueError):
            trial_risk(parts.assign(pfn=np.nan), "combined")

    def test_cox_context(self):
        x = pd.DataFrame(dict(age=[2, 3], fixed=[1, 1]), index=["a", "b"])
        y = pd.DataFrame(dict(PROGRESS=[1, 0], PROGRESSDAY=[300, 600]), index=x.index)
        query = pd.DataFrame(dict(age=[4], fixed=[3]), index=["c"])
        fit = Mock(return_value=np.array([.25]))
        self.assertEqual(opponent_risk(fit, x, y, query).loc["c"], .25)
        self.assertEqual(list(fit.call_args.args[0]), ["age"])
        with self.assertRaises(ValueError):
            opponent_risk(fit, x, y, x)
        with self.assertRaises(ValueError):
            opponent_risk(fit, x, y.iloc[::-1], query)

    def test_registry_unchanged_and_optional_models_skipped(self):
        patients = pd.DataFrame(index=["context"])
        for codes in ([1, 2, 1, 2], [2, 2], [1, 1], [1]):
            ids = pd.Index(list("abcd")[:len(codes)], name=ID)
            study = pd.Series(codes, index=ids, name="STUDYTYPE")
            base = pd.Series(np.linspace(.2, .7, len(ids)), index=ids)
            module = SimpleNamespace(train=patients, setup=Mock(),
                                     views=lambda query, split: {"core": query},
                                     fit_predict=lambda *args, **kw: lambda s, m: -np.arange(sum(m)))
            skipped = Mock(side_effect=AssertionError("Unexpected optional fit"))
            trial = trial_adjustment("half", fitter=skipped, pfn=skipped)
            with patch("trio_candidate.read_table", return_value=study.reset_index()):
                candidate = registry_adjustment(Path("."), module, trial)(base, None, patients, None, study)
            ids2 = ids[study == 2]
            ref = trio_blend(base, pd.Series(-np.arange(len(ids2)), index=ids2), study)
            pd.testing.assert_series_equal(candidate.loc[ids2], ref.loc[ids2])
            self.assertTrue(candidate.between(0, 1).all())
            skipped.assert_not_called()

    def test_shifts_preserve_clinical_view_and_original_records(self):
        full = pd.DataFrame({"stage": [1., 2.], "SAECOUNT": [3., 4.], "ECG_QT_latest": [8., 9.]})
        for tag in ("ECOG", "ECG", "VS"):
            for col in ("visits", "last_day", "first_day", "span", "followup_visits"):
                full[f"{tag}_{col}"] = [1., 0.]
        raw = full.copy()
        views = shift_views({"full": full, "core": full[["stage"]]})
        pd.testing.assert_frame_equal(full, raw)
        np.testing.assert_array_equal(views["core"].stage, [1., 2.] * 4)
        self.assertEqual(views["full"].loc[2, "VS_visits"], 5)
        self.assertEqual(views["full"].loc[3, "VS_visits"], 0)
        self.assertEqual(views["full"].loc[4, "SAECOUNT"], 0)
        self.assertTrue(np.isnan(views["full"].loc[6, "ECG_QT_latest"]))

    def test_selection_ignores_reshuffled_results_and_unaltered_folds(self):
        records = []
        for split in ("original", "repeat"):
            for scenario in ("registry", *CHECKS):
                scores = dict.fromkeys(TRIAL_WEIGHTS, .5)
                scores["combined" if split == "original" and scenario != "registry" else "half"] = .6
                records.append(dict(split=split, scenario=scenario, **scores))
        winner, _ = select(pd.DataFrame(records))
        self.assertEqual(winner, "combined")

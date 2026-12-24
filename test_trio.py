"""Checks for held-out Trio scores, blending and reuse across model seeds."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from features import ID
from trio_candidate import trio_blend
from trio_experiment import folds, predict_fold
from trio_report import KEYS, align_scores, recipes


class TrioTests(unittest.TestCase):
    def test_trial_unchanged_and_registry_ranked_separately(self):
        base = pd.Series([.23, .03, .46, .22, .91], index=list("abcde"))
        study = pd.Series([1, 2, 2, 1, 2], index=base.index)
        risk = pd.Series([3., 2., 1.], index=list("bce"))
        actual = trio_blend(base, risk, study)
        pd.testing.assert_series_equal(actual[study == 1], base[study == 1])
        np.testing.assert_allclose(actual[study == 2], [2/3, 2/3, 2/3])
        with self.assertRaises(ValueError):
            trio_blend(base, risk.iloc[::-1], study)

    def test_fold_alignment(self):
        patients = pd.DataFrame({"PROGRESS": [0, 1] * 10},
                                index=pd.Index([str(i) for i in range(20)], name=ID))
        keys = [(g, s, f, uid) for g, s, f, _, v in folds(patients) for uid in patients.index[v]]
        index = pd.MultiIndex.from_tuples(keys, names=KEYS)
        x = pd.DataFrame({"trio": np.arange(len(index))}, index=index)
        y = x.rename(columns={"trio": "baseline"})
        joined = align_scores(patients, x.iloc[::-1], y)
        np.testing.assert_array_equal(joined.trio, joined.baseline)
        with self.assertRaises(ValueError):
            align_scores(patients, x.iloc[1:], y)
        with self.assertRaises(ValueError):
            align_scores(patients, pd.concat([x, x.iloc[:1]]), y)
        wrong = x.reset_index()
        wrong.loc[0, "fold"] = 7
        with self.assertRaises(ValueError):
            align_scores(patients, wrong.set_index(KEYS), y)

    def test_blends_use_ranks_in_registry(self):
        rows = pd.DataFrame(dict(baseline=[0., 2., 2., 30.], trio=[4., 3., 2., 1.],
                                 trial_recipe=[5., 0., 1., 9.], wide=[2., 1., 3., 4.],
                                 wide_day=[.5, .25, .75, 1.], horizon=[.1, .5, .2, .9]))
        weights = dict(Wide_Exact=.39, Trio_ST2=.20, Day100_Reg=.19)
        pred = recipes(rows, weights)
        np.testing.assert_allclose(pred.blend20, [.4, .65, .6, .85])
        np.testing.assert_allclose(pred.blend50, [.625, .6875, .5625, .625])
        changed = recipes(rows.assign(trial_recipe=0.), weights)
        pd.testing.assert_frame_equal(pred.drop(columns="trial_recipe"), changed.drop(columns="trial_recipe"))

    def test_patient_separation_and_seed_cache(self):
        train = pd.DataFrame(dict(PROGRESS=[1, 0, 1, 0], PROGRESSDAY=[150, 220, 180, 240],
                                  age=[2, 3, 1, 4]), index=list("abcd"))
        model = Mock(side_effect=lambda spec, fit, x, s: x.age.to_numpy() + s)
        module = SimpleNamespace(train=train, X={"core": train[["age"]]}, predict_model=model)

        def fit_predict(fit, frame, views, studies, seeds):
            self.assertEqual(list(frame), ["age"])
            parts = [module.predict_model(("core", "cat"), fit, views["core"], s) for s in seeds]
            return lambda study, mask: np.mean(parts, axis=0)[mask] * study

        module.fit_predict = fit_predict
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(ValueError):
                predict_fold(module, [0, 1], [1, 2], (1,), path)
            predict_fold(module, [0, 1], [2, 3], (1,), path)
            scores = predict_fold(module, [0, 1], [2, 3], (1, 3), path)
            self.assertEqual(model.call_count, 2)
            self.assertIs(module.predict_model, model)
            np.testing.assert_array_equal(scores.trio, [6, 12])
            np.testing.assert_array_equal(scores.trial_recipe, [3, 6])

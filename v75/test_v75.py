"""Conditional risk sets, aggregation, split isolation and offline parity."""
import json
from pathlib import Path
from textwrap import dedent
import unittest
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v70 import source as S
from v71.build import INPUTS, MARKER, extract, read_anchor
from v74.model import FEATURES, combine
from .build import OUT, TRIAL, embedded, modify
from .model import (V75_SHARES, candidates, censor_before, cox_fit, earlier_score,
                    period_fits, survival_curve, v75_predict)


class SurvivalTest(unittest.TestCase):
    def setUp(self):
        self.t = np.array([120, 365, 365, 366, 730, 730, 731, 820, 990.])
        self.e = np.array([1, 1, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
        self.x = np.random.default_rng(4).normal(size=(len(self.t), 3))

    def test_boundaries_and_eligible_patients(self):
        with patch("v75.model.cox_fit", wraps=cox_fit) as fit:
            _, periods = period_fits(self.x, self.t, self.e)
        for k, (lo, hi) in enumerate(((0, 365), (365, 730), (730, np.inf))):
            keep = self.t > lo
            x, t, e = fit.call_args_list[k+1].args
            np.testing.assert_array_equal(x, self.x[keep])
            np.testing.assert_array_equal(t, np.minimum(self.t[keep], hi))
            np.testing.assert_array_equal(e, self.e[keep] & (self.t[keep] <= hi))
            dates, counts = periods[k][1:]
            np.testing.assert_array_equal(np.repeat(dates, counts), self.t[keep][e])

    def test_breslow_gradient_and_survival(self):
        beta, dates, counts = cox_fit(self.x, self.t, self.e)
        grad = np.zeros_like(beta)
        for i in np.flatnonzero(self.e):
            risk = self.x[self.t >= self.t[i]]
            grad += np.average(risk, axis=0, weights=np.exp(risk @ beta)) - self.x[i]
        np.testing.assert_allclose(grad / self.e.sum() + .5*beta, 0., atol=2e-5)
        pooled, fits = period_fits(self.x, self.t, self.e)
        curve = survival_curve(self.x, self.x, self.t, pooled, fits, 0.)
        baseline = [n / np.exp(self.x[self.t >= t] @ beta).sum() for t, n in zip(dates, counts)]
        expected = np.exp(-np.outer(np.exp(self.x @ beta), np.cumsum(baseline)))
        np.testing.assert_allclose(curve, expected)
        self.assertTrue((np.diff(curve, axis=1) <= 0).all())

    def test_empty_period_and_same_day_censoring(self):
        x, t, e = self.x[:3], self.t[:3], self.e[:3]
        pooled, fits = period_fits(x, t, e)
        self.assertEqual(len(fits[1][1]), 0)
        self.assertEqual(survival_curve(x, x, t, pooled, fits, 1.).shape, (3, 2))
        # At 365 one event is removed before one of seven remaining patients is censored.
        np.testing.assert_allclose(censor_before(self.t, self.e, np.array([365, 366, 730])),
                                   [1., 6/7, 6/7])

    def test_signed_order_integrates_all_possible_event_pairs(self):
        mass = np.array([[.5, .3, .2], [.1, .4, .5]])
        ref = np.array([.3, .2, .5])
        visibility = np.array([1., .4])
        def credit(i, j):
            return 0 if i == j else np.sign(j-i) * visibility[min(i, j)]
        exact = [sum(m[i]*ref[j]*credit(i, j) for i in range(3) for j in range(3)) for m in mass]
        actual = earlier_score(1-mass[:, :2].cumsum(1), 1-ref[:2].cumsum(), visibility)
        np.testing.assert_allclose(actual, exact)

    def test_target_order_and_fold_isolation(self):
        rng = np.random.default_rng(75)
        x = pd.DataFrame(rng.normal(size=(80, len(FEATURES))), columns=FEATURES)
        y = pd.DataFrame({"PROGRESSDAY": 100 + np.arange(70)*15, "PROGRESS": np.arange(70)%2})
        train, z = x.iloc[:70], x.iloc[70:]
        with patch("v75.model.candidates", wraps=candidates) as fits:
            a, share = v75_predict(train, y, z)
        self.assertIn(share, V75_SHARES)
        self.assertEqual(fits.call_count, 4)
        seen = []
        for call in fits.call_args_list[:3]:
            fit, labels, held = call.args
            self.assertTrue(fit.index.equals(labels.index))
            self.assertFalse(len(fit.index.intersection(held.index)))
            seen.extend(held.index)
        self.assertEqual(sorted(seen), list(train.index))
        b = candidates(train, y, z.iloc[::-1])
        for key in a:
            np.testing.assert_allclose(a[key], b[key][::-1], atol=1e-12)
        for labels, query in ((y.iloc[::-1], z), (y, x), (y.assign(PROGRESSDAY=99), z),
                              (y.assign(PROGRESS=0), z), (y, z.assign(PROGRESS=1))):
            with self.assertRaises(ValueError):
                candidates(train, labels, query)


class OfflineTest(unittest.TestCase):
    def test_pinned_scorer(self):
        meta = json.loads((OUT / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertFalse(meta["enable_internet"])
        for k, value in INPUTS.items():
            self.assertEqual(meta[k], value)
        book = nbformat.read(OUT / meta["code_file"], as_version=4)
        nbformat.validate(book)
        for c in book.cells:
            if c.cell_type == "code":
                compile(c.source, c.id, "exec")
                self.assertFalse(c.outputs)
        code = extract(book.cells[1].source)
        self.assertEqual(code, modify(read_anchor()))
        self.assertNotIn("from v74", code)
        self.assertEqual(code.split("# V75 trial model\n")[1].split(MARKER)[0].strip(), embedded().strip())
        with self.assertRaises(ValueError):
            modify(read_anchor() + " ")

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "competition preview")
    def test_embedded_preview(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, recency_table=S.recency_table,
                   landmark_table=S.landmark_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   threadpool_limits=threadpool_limits)
        exec(embedded(), env)
        for idx, rows in test.groupby("STUDYTYPE").indices.items():
            patients, visits = S.patient_subset(test, tables, rows)
            anchor = S.rank01(np.arange(len(rows)))
            env.update(patients=patients, visits=visits, study={1:"trial", 2:"registry"}[idx],
                       rows=rows, day99_final=lambda *_: anchor)
            exec(dedent(TRIAL), env)
            if idx == 2:
                np.testing.assert_array_equal(env["prediction"][rows], anchor)
            else:
                heads, choice = v75_predict(env["source"], env["labels"], env["target"])
                self.assertGreater(np.ptp(heads[choice]), 0)
                np.testing.assert_allclose(env["trial_risk"], heads[choice])
                np.testing.assert_array_equal(env["prediction"][rows], combine(anchor, heads[choice], "trial"))
        self.assertTrue(np.isfinite(env["prediction"]).all())

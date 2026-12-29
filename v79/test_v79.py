"""Checks for the period objective, replay partition and embedded scorer."""
import json
from pathlib import Path
from textwrap import dedent
import unittest

import nbformat
import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from v64.model import pairs
from v70 import source as S
from v71.build import INPUTS, extract, read_anchor, verify_v71
from v74.reference import splits
from v78.model import graph78, projection78, scale78
from v78.test_v78 import toy
from .build import OUT, TRIAL, embedded, modify
from .diagnostic import linear_logit, normalized_panel
from .evaluate import periods
from .model import blocks79, moments79, objective79, panel79, predict79
from .overlap import changes
from .reference import SEED
from .replication import preprocessing


class ObjectiveTest(unittest.TestCase):
    def test_periods(self):
        y = pd.DataFrame({"PROGRESSDAY": [464, 464, 464, 465, 829, 830, 850],
                          "PROGRESS": [1, 1, 0, 1, 1, 1, 0]})
        groups = dict(periods(y))
        self.assertEqual(set(groups["year1"][0]), {0, 1})
        self.assertEqual(set(groups["year2"][0]), {3, 4})
        self.assertEqual(set(groups["year3plus"][0]), {5})
        self.assertEqual(set(groups["late"][0]), {3, 4, 5})
        self.assertIn((0, 2), set(zip(*groups["overall"])))
        self.assertNotIn((0, 1), set(zip(*groups["overall"])))

    def test_moments(self):
        x, y, _ = toy()
        x = x.iloc[:, :7].to_numpy()
        edge, _ = graph78(y)
        gram, direction = moments79(x, edge)
        i, j = pairs(*y.to_numpy().T)
        d = x[i] - x[j]
        np.testing.assert_allclose(gram, d.T @ d / len(i), atol=1e-12)
        np.testing.assert_allclose(direction, d.mean(axis=0), atol=1e-12)
        with self.assertRaises(ValueError):
            moments79(x, np.zeros_like(edge))

    def test_gradient(self):
        x, y, _ = toy()
        t = np.r_[np.arange(100, 125), np.arange(500, 525), np.arange(850, 880)]
        y = y.assign(PROGRESSDAY=t, PROGRESS=1)
        args = blocks79(x.iloc[:, :6].to_numpy(), y)
        self.assertEqual(args[0].shape, (4, 6, 6))
        beta = np.linspace(-.1, .1, 6)
        err = check_grad(lambda b: objective79(b, *args)[0], lambda b: objective79(b, *args)[1], beta)
        self.assertLess(err, 1e-6)

    def test_sparse_periods_and_pooled_parity(self):
        x, y, z = toy()
        y = y.assign(PROGRESS=(y.index < 8).astype(int))
        primary, pooled = predict79(x, y, z)
        a, b, _ = scale78(x, z, True)
        expected = b @ projection78(a, graph78(y)[0])
        np.testing.assert_allclose(expected, pooled, atol=1e-12)
        np.testing.assert_allclose(primary, pooled, atol=1e-12)

    def test_order_and_separation(self):
        x, y, z = toy()
        score = predict79(x, y, z)[0]
        reflected = predict79(x.iloc[::-1], y.iloc[::-1], z.iloc[::-1])[0]
        np.testing.assert_allclose(score, reflected[::-1], atol=1e-9)
        for train, labels, query in ((x, y.iloc[::-1], z), (x, y, x), (x, y, z.iloc[:0]),
                                     (x, y, z.drop(columns=z.columns[0])),
                                     (x.assign(PROGRESS=0), y, z.assign(PROGRESS=1)),
                                     (x, y.assign(PROGRESS=0), z)):
            with self.assertRaises(ValueError):
                predict79(train, labels, query)

    def test_linear_logit(self):
        x, y, z = toy()
        x, z = x.iloc[:, :5].to_numpy(), z.iloc[:, :5].to_numpy()
        score, gap = linear_logit(x, z, y, .4)
        i, j = pairs(*y.to_numpy().T)
        d = x[j] - x[i]
        def explicit(beta):
            u = d @ beta
            return np.logaddexp(0., u).mean() + .2*(beta @ beta), d.T @ expit(u) / len(u) + .4*beta
        fit = minimize(explicit, np.zeros(5), jac=True, tol=1e-10)
        np.testing.assert_allclose(score, z @ fit.x, atol=1e-6)
        self.assertTrue(np.isfinite(gap).all())

    def test_train_only_transforms(self):
        x, _, z = toy()
        x.iloc[:15, 0] = np.nan
        x.iloc[:, 1] = 2.
        z.iloc[1, 0] = np.nan
        original = [*preprocessing(x, z), ("normalized", *normalized_panel(x, z))]
        changed = z.copy()
        changed.iloc[0] = 1e8
        altered = [*preprocessing(x, changed), ("normalized", *normalized_panel(x, changed))]
        for (key, a, b), (other, c, d) in zip(original, altered):
            self.assertEqual(key, other)
            self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b[1:], d[1:])

    def test_overlap_accounting(self):
        ij = np.array([0, 1, 2]), np.array([1, 2, 3])
        row = changes(ij, np.array([1, 2, 3, 4]), np.array([4, 2, 3, 3]),
                      np.array([4, 3, 2, 2]))
        self.assertEqual(row["new_change"], 3)
        self.assertEqual(row["same_change"], 2)
        self.assertAlmostEqual(row["shared_gain"], .5)
        self.assertAlmostEqual(row["shared_gain"]+row["other_gain"], row["delta"])

    def test_check_partition(self):
        _, y, _ = toy()
        jobs = list(splits(y, (SEED,)))
        self.assertEqual(len(jobs), 5)
        np.testing.assert_array_equal(np.sort(np.concatenate([j[3] for j in jobs])), y.index)
        for seed, _, train, query in jobs:
            self.assertEqual(seed, SEED)
            self.assertFalse(set(train) & set(query))


class NotebookTest(unittest.TestCase):
    def test_pinned_notebook(self):
        meta = json.loads((OUT / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertFalse(meta["enable_internet"])
        for key, value in INPUTS.items():
            self.assertEqual(meta[key], value)
        book = nbformat.read(OUT / meta["code_file"], as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, cell.id, "exec")
                self.assertFalse(cell.outputs)
        self.assertEqual(extract(book.cells[1].source), modify(read_anchor()))
        self.assertNotRegex(embedded(), r"from v[0-9]+")
        with self.assertRaises(ValueError):
            modify(read_anchor()+" ")

    def test_embedded_parity(self):
        env = dict(np=np, minimize=minimize)
        exec(embedded(), env)
        x, y, z = toy()
        np.testing.assert_allclose(env["predict79"](x, y, z)[0], predict79(x, y, z)[0])

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "competition preview")
    def test_preview_and_registry(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        with self.assertRaisesRegex(ValueError, "Post-landmark"):
            panel79(train, {**tabs, "ECG": tabs["ECG"].assign(ECGDAY=100)})
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, np=np, minimize=minimize,
                   probit_table=S.probit_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   rank01=S.rank01, threadpool_limits=threadpool_limits)
        exec(embedded(), env)
        for idx, rows in test.groupby("STUDYTYPE").indices.items():
            patients, visits = S.patient_subset(test, tables, rows)
            anchor = S.rank01(np.arange(len(rows)))
            env.update(patients=patients, visits=visits, study={1:"trial", 2:"registry"}[idx],
                       rows=rows, day99_final=lambda *_: anchor)
            exec(dedent(TRIAL), env)
            expected = S.rank01(env["risk79"]) if idx == 1 else anchor
            np.testing.assert_array_equal(env["prediction"][rows], expected)
        sample = pd.read_csv("data/raw/sample_submission.csv", dtype={S.ID: str})
        saved = sample[[S.ID]].merge(test[[S.ID]].assign(prediction=env["prediction"]), on=S.ID)
        verify_v71(sample, test, saved)

"""Numerical, partition, archived-component and notebook parity checks."""
import json
from pathlib import Path
from textwrap import dedent
import unittest
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from v64.model import pairs
from v70 import source as S
from v71.build import INPUTS, MARKER, extract, read_anchor
from v74.model import FEATURES
from v75.model import candidates
from v76.model import v76_predict, VISIT_COLUMNS
from .build import OUT, TRIAL, embedded, modify
from .model import blend77, errors77, heads77, stack77, weights77


def toy():
    rng = np.random.default_rng(77)
    x = pd.DataFrame(rng.normal(size=(100, len(FEATURES)+4)),
                     columns=[*FEATURES, "a", "b", "c", "d"])
    y = pd.DataFrame({"PROGRESSDAY": 100+np.arange(80)*10, "PROGRESS": np.arange(80)%2})
    flags = pd.DataFrame({"therapy2": np.arange(80)%3 == 1})
    return x.iloc[:80], y, flags, x.iloc[80:]


class StackTest(unittest.TestCase):
    def test_pairs_and_ties(self):
        y = pd.DataFrame({"PROGRESSDAY": [110, 110, 110, 150, 500],
                          "PROGRESS": [1, 1, 0, 1, 0]})
        ranks = np.array([[3, 2], [3, 4], [3, 3], [2, 1], [1, 5]])
        errors, groups = errors77(ranks, y, pd.DataFrame({"same": [True]*5}))
        i, j = pairs(*y.to_numpy().T)
        np.testing.assert_array_equal(errors, (ranks[i] < ranks[j]) + .5*(ranks[i] == ranks[j]))
        self.assertFalse(groups)

    def test_correlated_errors(self):
        # Two equivalent votes should jointly get the same weight as the complementary vote.
        err = np.tile([[0., 0., 1.], [1., 1., 0.]], (50, 1))
        w = weights77([(err, [])])
        np.testing.assert_allclose(w, [.25, .25, .50], atol=1e-6)
        v = weights77([(np.column_stack((err[:, 0], np.zeros(len(err)))), [])])
        np.testing.assert_allclose(v, [0., 1.], atol=1e-6)

    def test_nested_isolation(self):
        x, y, flags, z = toy()
        seen = []
        def fake(a, labels, b):
            self.assertTrue(a.index.equals(labels.index))
            self.assertFalse(len(a.index.intersection(b.index)))
            self.assertTrue(a.index.isin(x.index).all())
            seen.append(b.index)
            return rankdata(b.iloc[:, :3], axis=0)/len(b)
        with patch("v77.model.heads77", fake):
            ranks, w, plain = stack77(x, y, flags, z)
        self.assertEqual(len(seen), 4)
        self.assertEqual(sorted(np.concatenate(seen[:3])), list(x.index))
        self.assertTrue(seen[-1].equals(z.index))
        self.assertEqual(ranks.shape, (20, 3))
        for weights in (w, plain):
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertTrue((weights >= 0).all())
        for a, labels, f, b in ((x, y.iloc[::-1], flags, z), (x, y, flags, x),
                                 (x, y, flags.iloc[::-1], z), (x, y, flags, z.assign(PROGRESS=1))):
            with self.assertRaises(ValueError):
                stack77(a, labels, f, b)

    def test_early_and_static_match_prior_models(self):
        x, y, _, z = toy()
        heads = heads77(x, y, z)
        a, b = x[list(FEATURES)], z[list(FEATURES)]
        old = candidates(a, y, b)["early"]
        def visits(df):
            return df.join(pd.DataFrame(np.nan, columns=VISIT_COLUMNS, index=df.index))
        static = v76_predict(visits(a), y, visits(b), controls=True, seeds=(1,), pre_steps=0)["static"]
        np.testing.assert_array_equal(heads[:, 1], rankdata(old)/len(z))
        np.testing.assert_array_equal(heads[:, 2], rankdata(static.astype(float))/len(z))

    def test_anchor_share_and_permutation(self):
        anchor = np.array([1, 2, 3, 4])
        ranks = np.array([[4, 3], [3, 4], [2, 1], [1, 2]])/4
        w = np.array([.5, .5])
        out = blend77(anchor, ranks, w)
        np.testing.assert_allclose(out, [.375, .875, .375, .875])
        np.testing.assert_allclose(blend77(anchor[::-1], ranks[::-1], w), out[::-1])
        for bad in ([.6, .6], [-.5, 1.5], [np.nan, np.nan]):
            with self.assertRaises(ValueError):
                blend77(anchor, ranks, np.array(bad))


class NotebookTest(unittest.TestCase):
    def test_pinned_scorer(self):
        meta = json.loads((OUT / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertFalse(meta["enable_internet"])
        for k, value in INPUTS.items():
            self.assertEqual(meta[k], value)
        book = nbformat.read(OUT / meta["code_file"], as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, cell.id, "exec")
                self.assertFalse(cell.outputs)
        code = extract(book.cells[1].source)
        self.assertEqual(code, modify(read_anchor()))
        extra = code.split("# V77 trial model\n")[1].split(MARKER)[0]
        self.assertEqual(extra.strip(), embedded().strip())
        self.assertNotRegex(extra, r"from (v[0-9]+|probit_tuning) ")
        with self.assertRaises(ValueError):
            modify(read_anchor()+" ")

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "competition preview")
    def test_embedded_preview(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, recency_table=S.recency_table,
                   landmark_table=S.landmark_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   probit=S.probit, ProbitScale=S.ProbitScale, probit_table=S.probit_table,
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
                w = env["weights"]
                self.assertAlmostEqual(w.sum(), 1.)
                self.assertTrue((w >= 0).all())
                np.testing.assert_array_equal(env["prediction"][rows], blend77(anchor, env["ranks"], w))
                print("Full training trial weights", w.round(6))
        self.assertTrue(np.isfinite(env["prediction"]).all())

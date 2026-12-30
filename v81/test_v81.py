"""Unit, isolation and offline packaging checks."""
import json
from pathlib import Path
from textwrap import dedent
import unittest

import nbformat
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v70 import source as S
from v71.build import INPUTS, extract, read_anchor, verify_v71
from .build import OUT, TRIAL, embedded, modify
from .external import landmark
from .projection import proxy
from .model import panel81, groups81, fit81, transform81, adjust81


def fixture():
    rng = np.random.default_rng(81)
    x = pd.DataFrame(rng.integers(2, size=(80, 5)), columns=list("abcde")).astype(float)
    y = pd.DataFrame(dict(PROGRESSDAY=101 + np.arange(len(x)), PROGRESS=np.arange(len(x)) % 2))
    return x, y, pd.Series(np.arange(len(x)) // 20)


class ModelTest(unittest.TestCase):
    def test_pair_weighting(self):
        x = pd.DataFrame(dict(a=[1., 0., 0., 1., 1.]))
        groups = pd.Series([0, 0, 1, 1, 1])
        y = pd.DataFrame(dict(PROGRESSDAY=[180, 180, 150, 160, 170], PROGRESS=[1, 0, 1, 0, 0]))
        # One tied event/censor comparison cancels two opposite comparisons in group 1.
        self.assertAlmostEqual(fit81(x, y, groups)[2][0], 0.)
        self.assertLess(fit81(x, y, groups*0)[2][0], 0.)
        with self.assertRaises(ValueError):
            fit81(x, y, pd.Series(x.index))
        with self.assertRaises(ValueError):
            fit81(x, y.iloc[::-1], groups)

    def test_missing_and_order(self):
        x, y, g = fixture()
        fit = fit81(x, y, g)
        np.testing.assert_allclose(transform81(fit, x*np.nan)[1], 0.)
        with self.assertRaises(ValueError):
            transform81(fit, x.iloc[:, ::-1])
        anchor = np.arange(len(x))/len(x)
        np.testing.assert_array_equal(adjust81(anchor, fit, x*np.nan), anchor)
        new = adjust81(anchor, fit, x)
        self.assertTrue(np.isfinite(new).all())
        np.testing.assert_array_equal(new, adjust81(anchor[::-1], fit, x.iloc[::-1])[::-1])

    def test_baseline(self):
        base = pd.DataFrame(dict(USUBJID=[1, 2], AGEGROUP=[2, 3], STAGEINIT=[1, 8],
                                 MENOSTAT=[1, np.nan], THERAPY2=[1, 0], PROGRESS=[0, 1],
                                 **{f"METALOC{i}": [0, int(i <= 3)] for i in range(1, 7)}))
        tabs = {"ECOG": pd.DataFrame(dict(USUBJID=[1, 1, 1, 2], ECOGDAY=[10, -2, -46, 15],
                                          ECOG=[1, 0, 1, 1]))}
        x = panel81(base, tabs)
        np.testing.assert_allclose(x, [[0, 0, 0, 0, 0], [1, np.nan, 1, np.nan, 1]])
        pd.testing.assert_frame_equal(x, panel81(base.drop(columns="PROGRESS"), tabs))
        tabs["VS"] = pd.DataFrame(dict(USUBJID=[1], VSTESTDAY=[100]))
        with self.assertRaises(ValueError):
            groups81(base, tabs)

    def test_projection(self):
        x, _, _ = fixture()
        scores = pd.DataFrame(dict(rank=3*x.a - 2*x.b + 1))
        r2, pred = proxy(x, x.iloc[:10], scores)
        np.testing.assert_allclose(r2, 1.)
        np.testing.assert_allclose(pred, scores.iloc[:10], atol=1e-12)

    def test_landmark(self):
        data = pd.DataFrame(dict(time=[0., 3., 4., 12.], event=[0, 1, 0, 1]))
        self.assertEqual(landmark(data).time.tolist(), [4., 12.])
        with self.assertRaises(ValueError):
            landmark(data.assign(time=-1))


class NotebookTest(unittest.TestCase):
    def test_embedded_parity(self):
        env = dict(np=np, pd=pd, scores_of=S.scores_of, rank01=S.rank01)
        exec(embedded(), env)
        x, y, g = fixture()
        a = S.rank01(x.a + x.b*.4 + np.linspace(0., .2, len(x)))
        expected = adjust81(a, fit81(x, y, g), x)
        self.assertFalse(np.array_equal(expected, a))
        np.testing.assert_array_equal(env["adjust81"](a, env["fit81"](x, y, g), x), expected)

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

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "competition preview")
    def test_preview_and_registry(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, np=np, pd=pd, ProbitScale=S.ProbitScale,
                   probit_table=S.probit_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   rank01=S.rank01, scores_of=S.scores_of, threadpool_limits=threadpool_limits)
        exec(embedded(), env)
        for idx, rows in test.groupby("STUDYTYPE").indices.items():
            patients, visits = S.patient_subset(test, tables, rows)
            anchor = S.rank01(np.arange(len(rows)))
            env.update(patients=patients, visits=visits, study={1:"trial", 2:"registry"}[idx],
                       rows=rows, day99_final=lambda *_: anchor)
            exec(dedent(TRIAL), env)
            expected = anchor
            np.testing.assert_array_equal(env["prediction"][rows], expected)
        sample = pd.read_csv("data/raw/sample_submission.csv", dtype={S.ID: str})
        saved = sample[[S.ID]].merge(test[[S.ID]].assign(prediction=env["prediction"]), on=S.ID)
        verify_v71(sample, test, saved)

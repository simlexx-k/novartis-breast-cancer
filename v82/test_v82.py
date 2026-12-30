"""Independent objective, treatment clocks, input separation and notebook tests."""
import json
from pathlib import Path
from textwrap import dedent
import unittest

import nbformat
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v64.model import pairs
from v70 import source as S
from v71.build import INPUTS, extract, read_anchor, verify_v71
from v78.test_v78 import toy
from v79.model import panel79
from .build import OUT, TRIAL, embedded, modify
from .model import clocks82, redundancy82, fit82


class RankTest(unittest.TestCase):
    def test_explicit_ridge(self):
        x, y, z = toy()
        x, z = x.iloc[:, :4].copy(), z.iloc[:, :4].copy()
        x.columns = z.columns = ["p_grade", "q_score", "v_weight", "other"]
        scale = S.ProbitScale(x)
        a, b = scale(x), scale(z)
        i, j = pairs(*y.to_numpy().T)
        diff = a[i] - a[j]
        penalty = np.diag(9./np.array([3., .35, .65, 1.]))
        beta = np.linalg.solve(diff.T @ diff + len(i)*penalty, diff.sum(axis=0))
        np.testing.assert_allclose(fit82(x, y, z), b @ beta, atol=1e-12)

    def test_isolation(self):
        x, y, z = toy()
        actual = fit82(x, y, z)
        np.testing.assert_allclose(actual[:3], fit82(x, y, z.iloc[:3]))
        np.testing.assert_allclose(actual, fit82(x.assign(clock_a=1.), y, z.assign(clock_a=-10.)))
        np.testing.assert_allclose(actual, fit82(x.iloc[::-1], y.iloc[::-1], z))
        for a, b, c in ((x, y.iloc[::-1], z), (x, y, x), (x, y, z.iloc[:, ::-1]),
                        (x.assign(PROGRESS=0), y, z.assign(PROGRESS=1))):
            with self.assertRaises(ValueError):
                fit82(a, b, c)

    def test_duplicate_weight(self):
        a = np.array([1., -1., 0., 0.])
        b = np.array([0., 0., 1., -1.])
        np.testing.assert_allclose(redundancy82(np.column_stack((a, a, -a, b))), [3, 3, 3, 1])

    def test_finished_and_open(self):
        base = pd.DataFrame(dict(USUBJID=[2, 1, 3]))
        med = pd.DataFrame(dict(USUBJID=[1, 2], PTMEDSTARTDAY=[-45., -60.], PTMEDENDDAY=[-10., np.nan],
                                PTMEDREAS=[1., np.nan], PTMEDBRESP=[4., np.nan]))
        out = clocks82(base, {"PriorMED": med})
        self.assertEqual(list(out.index), [2, 1, 3])
        self.assertAlmostEqual(out.loc[1, "clock_progress_short"] + out.loc[1, "clock_progress_long"],
                               np.exp(-109./730.5))
        self.assertGreater(out.loc[2, "clock_open"], 0)
        self.assertEqual(out.loc[2, "clock_stop_1"], 0)
        self.assertEqual(out.loc[3].sum(), 0)
        with self.assertRaises(ValueError):
            clocks82(base, {"PriorMED": med.assign(PTMEDENDDAY=100)})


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
        env = dict(np=np, ProbitScale=S.ProbitScale, pd=pd)
        exec(embedded(), env)
        x, y, z = toy()
        np.testing.assert_allclose(env["fit82"](x, y, z), fit82(x, y, z))

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "competition preview")
    def test_preview_and_registry(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        with self.assertRaisesRegex(ValueError, "Post-landmark"):
            panel79(train, {**tabs, "ECG": tabs["ECG"].assign(ECGDAY=100)})
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, np=np, ProbitScale=S.ProbitScale, pd=pd,
                   probit_table=S.probit_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   rank01=S.rank01, threadpool_limits=threadpool_limits)
        exec(embedded(), env)
        for idx, rows in test.groupby("STUDYTYPE").indices.items():
            patients, visits = S.patient_subset(test, tables, rows)
            anchor = S.rank01(np.arange(len(rows)))
            env.update(patients=patients, visits=visits, study={1:"trial", 2:"registry"}[idx],
                       rows=rows, day99_final=lambda *_: anchor)
            exec(dedent(TRIAL), env)
            expected = S.rank01(env["risk82"]) if idx == 1 else anchor
            np.testing.assert_array_equal(env["prediction"][rows], expected)
        sample = pd.read_csv("data/raw/sample_submission.csv", dtype={S.ID: str})
        saved = sample[[S.ID]].merge(test[[S.ID]].assign(prediction=env["prediction"]), on=S.ID)
        verify_v71(sample, test, saved)

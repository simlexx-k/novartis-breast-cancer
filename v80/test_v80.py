"""Timing, model isolation, baseline preservation and notebook checks."""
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
from v78.test_v78 import toy
from .build import OUT, TRIAL, embedded, modify
from .evaluate import by_coverage
from .model import dates80, timing80, history80, fit80, adjust80


class HistoryTest(unittest.TestCase):
    def test_endpoints_and_order(self):
        a = np.array([[-20, -10]])
        b = np.array([[-10, 1], [-5, 3]])
        f = timing80(a, b)
        self.assertEqual(f["overlap"], .5)
        self.assertEqual(f["order"], .5)
        self.assertAlmostEqual(f["close"], (1.+np.exp(-5/180.))/2)
        reverse = timing80(b, a)
        for field in f:
            self.assertAlmostEqual(f[field], reverse[field] * (-1 if "order" in field else 1))

    def test_valid_intervals(self):
        t = pd.DataFrame(dict(USUBJID=[1]*5, start=[0., 0., 6., 5., 7.], end=[1., 1., 5., 7.5, np.nan]))
        np.testing.assert_array_equal(dates80(t, "start", "end")[1], [[0., 1.], [5., 7.5]])
        with self.assertRaises(ValueError):
            dates80(t.assign(end=100.), "start", "end")
        with self.assertRaises(ValueError):
            dates80(t.assign(start=-np.inf), "start", "end")

    def test_history_alignment(self):
        tables = dict(PriorMED=pd.DataFrame(dict(USUBJID=["A"], PTMEDSTARTDAY=[-2], PTMEDENDDAY=[1])),
                      PriorRAD=pd.DataFrame(columns=["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY"]),
                      PriorSUR=pd.DataFrame(dict(USUBJID=["A","B","A"], SURGERYDAY=[0, 2, 0])))
        ids = pd.Index(["B", "A", "C"])
        frame = history80(ids, tables)
        self.assertTrue(frame.index.equals(ids))
        self.assertEqual(frame.shape, (3, 30))
        self.assertEqual(frame.loc["A", "time_med_sur_overlap"], 1.)
        self.assertEqual(frame.loc["A", "hist_sur_count"], 1.)
        self.assertEqual(frame.loc["B", "time_med_sur_overlap"], 0.)
        self.assertEqual(frame.loc["C"].sum(), 0.)
        empty = history80(ids, {k: t.iloc[:0] for k, t in tables.items()})
        self.assertTrue(frame.columns.equals(empty.columns))
        self.assertFalse(empty.to_numpy().any())


def example():
    x, y, z = toy()
    for frame in (x, z):
        frame["hist_sur_count"] = frame.index % 3
        frame["time_med_sur_order"] = frame.index % 2
    return x, y, z


class ModelTest(unittest.TestCase):
    def test_null_timing(self):
        x, y, z = example()
        x["time_med_sur_order"] = 0.
        _, before, after, sigma = fit80(x, y, z)
        np.testing.assert_array_equal(before, after)
        anchor = S.rank01(np.arange(len(z)))
        np.testing.assert_array_equal(adjust80(anchor, before, after, sigma), anchor)

    def test_patient_isolation(self):
        x, y, z = example()
        expected = fit80(x, y, z)
        permuted = fit80(x.iloc[::-1], y.iloc[::-1], z.iloc[::-1])
        for a, b in zip(expected[:3], permuted[:3]):
            np.testing.assert_allclose(a, b[::-1], atol=1e-10)
        changed = z.copy()
        changed.iloc[0] = 1e7
        for a, b in zip(expected[:3], fit80(x, y, changed)[:3]):
            np.testing.assert_allclose(a[1:], b[1:], atol=1e-10)
        for train, labels, target in ((x, y.iloc[::-1], z), (x, y, x), (x, y, z.iloc[:0]),
                                      (x.assign(PROGRESS=0), y, z.assign(PROGRESS=1)),
                                      (x, y.assign(PROGRESS=0), z)):
            with self.assertRaises(ValueError):
                fit80(train, labels, target)

    def test_pair_coverage(self):
        ij = np.array([0, 1, 2]), np.array([1, 2, 3])
        covered = np.array([False, False, True, True])
        lower = np.arange(4.)
        changes = by_coverage(ij, covered, lower, -lower)
        np.testing.assert_allclose(list(changes.values()), [1/3]*3)

    def test_shift_limit(self):
        anchor = np.arange(1., 6.)/5
        zeros = np.zeros(5)
        after = np.array([10., 10., -10., -10., -10.])
        out = adjust80(anchor, zeros, after, 1.)
        np.testing.assert_array_equal(out, S.rank01(S.scores_of(anchor) + .5*np.sign(after)))
        np.testing.assert_array_equal(adjust80(anchor, zeros, after, 0.), anchor)
        with self.assertRaises(ValueError):
            adjust80(anchor, zeros, after, np.nan)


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
        env = dict(np=np, pd=pd, ProbitScale=S.ProbitScale)
        exec(embedded(), env)
        x, y, z = example()
        for a, b in zip(env["fit80"](x, y, z), fit80(x, y, z)):
            np.testing.assert_allclose(a, b)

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
            expected = adjust80(anchor, env["prior80"], env["joint80"], env["sigma80"]) if idx == 1 else anchor
            np.testing.assert_array_equal(env["prediction"][rows], expected)
        sample = pd.read_csv("data/raw/sample_submission.csv", dtype={S.ID: str})
        saved = sample[[S.ID]].merge(test[[S.ID]].assign(prediction=env["prediction"]), on=S.ID)
        verify_v71(sample, test, saved)

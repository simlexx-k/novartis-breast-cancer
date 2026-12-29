"""Check pair semantics, inference isolation, numerical controls and notebook parity."""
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
from v74.model import FEATURES
from .audit import audit
from .build import OUT, TRIAL, embedded, modify
from .model import graph78, match78, predict78, projection78, scale78, transfer78


def toy():
    rng = np.random.default_rng(78)
    x = pd.DataFrame(rng.normal(size=(120, len(FEATURES))), columns=FEATURES)
    y = pd.DataFrame({"PROGRESSDAY": 100+np.arange(80)*10, "PROGRESS": np.arange(80)%2})
    return x.iloc[:80].copy(), y, x.iloc[80:].copy()


class TransferTest(unittest.TestCase):
    def test_event_censor_ties(self):
        y = pd.DataFrame({"PROGRESSDAY": [110, 110, 110, 150, 500],
                          "PROGRESS": [1, 1, 0, 1, 0]})
        edge, _ = graph78(y)
        np.testing.assert_array_equal(np.where(edge), pairs(*y.to_numpy().T))
        self.assertEqual(edge[0, 1], 0)
        self.assertEqual(edge[1, 2], 1)

    def test_edge_regression(self):
        x, y, _ = toy()
        edge, _ = graph78(y)
        i, j = np.where(edge)
        a = x.to_numpy()
        d = a[i] - a[j]
        explicit = np.linalg.solve(d.T @ d + .7*len(i)*np.eye(a.shape[1]), d.sum(0))
        np.testing.assert_allclose(projection78(a, edge), explicit, atol=1e-12)

    def test_exact_transfer(self):
        edge = np.triu(np.ones((3, 3)), 1)
        np.testing.assert_allclose(transfer78(np.eye(3), edge), [1., 0., -1.])
        # 0.75*0.8 versus 0.25*0.2, conditional on distinct donors.
        weights = np.array([[.75, .25, 0.], [.2, .8, 0.]])
        np.testing.assert_allclose(transfer78(weights, edge), [11/13, -11/13])
        np.testing.assert_array_equal(transfer78(np.ones((2, 1)), np.zeros((1, 1))), [0., 0.])

    def test_mass(self):
        cost = np.array([[0., 5., 100.], [0., 4., 99.]])
        weights = match78(cost)
        np.testing.assert_allclose(weights.sum(1), 1.)
        self.assertTrue((weights > 0.).all())
        self.assertLess(weights.sum(0).max(), match78(cost, False).sum(0).max())

    def test_reliability(self):
        x, _, z = toy()
        z.iloc[:, 0] = np.nan
        z.iloc[:, 1] = 0.
        x.iloc[:, 2] = np.nan
        a, b, rel = scale78(x, z, True)
        np.testing.assert_array_equal(rel.iloc[:3], 0.)
        for matrix in (a, b):
            np.testing.assert_array_equal(matrix[:, :3], 0.)
        np.testing.assert_array_equal(scale78(x, z.iloc[:3], True)[2].iloc[:2], 1.)

    def test_order_and_invalid_data(self):
        x, y, z = toy()
        risk = predict78(x, y, z)[0]
        np.testing.assert_allclose(predict78(x.iloc[::-1], y.iloc[::-1], z.iloc[::-1])[0],
                                   risk[::-1], atol=1e-12)
        self.assertGreater(np.ptp(risk), 0.)
        for labels, query in ((y.iloc[::-1], z), (y, x), (y, z.assign(PROGRESS=1)),
                              (y.assign(PROGRESS=0), z), (y.assign(PROGRESSDAY=99), z),
                              (y.assign(PROGRESS=.5), z), (y, z.iloc[:0])):
            with self.assertRaises(ValueError):
                predict78(x, labels, query)

    @unittest.skipUnless(Path("artifacts/v77/full.csv").exists(), "historical artifacts")
    def test_submission_history(self):
        frame = audit()
        self.assertEqual(len(frame), 7)
        self.assertTrue((frame.local_gain > 0).all())
        self.assertEqual((frame.after < frame.before).sum(), 4)
        self.assertEqual((frame.after == frame.before).sum(), 3)


class NotebookTest(unittest.TestCase):
    def test_pinned_source(self):
        metadata = json.loads((OUT / "kernel-metadata.json").read_text())
        self.assertTrue(metadata["is_private"])
        self.assertFalse(metadata["enable_internet"])
        for k, v in INPUTS.items():
            self.assertEqual(metadata[k], v)
        book = nbformat.read(OUT / metadata["code_file"], as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, cell.id, "exec")
                self.assertFalse(cell.outputs)
        self.assertEqual(extract(book.cells[1].source), modify(read_anchor()))
        self.assertNotRegex(embedded(), r"from v[0-9]+")
        with self.assertRaises(ValueError):
            modify(read_anchor()+" ")

    def test_adaptive_parity(self):
        env = {}
        exec(embedded(), env)
        x, y, z = toy()
        np.testing.assert_allclose(env["predict78"](x, y, z)[0], predict78(x, y, z)[0])

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "competition preview")
    def test_preview_and_registry(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, recency_table=S.recency_table,
                   landmark_table=S.landmark_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   rank01=S.rank01, threadpool_limits=threadpool_limits)
        exec(embedded(), env)
        for idx, rows in test.groupby("STUDYTYPE").indices.items():
            patients, visits = S.patient_subset(test, tables, rows)
            anchor = S.rank01(np.arange(len(rows)))
            env.update(patients=patients, visits=visits, study={1:"trial", 2:"registry"}[idx],
                       rows=rows, day99_final=lambda *_: anchor)
            exec(dedent(TRIAL), env)
            expected = S.rank01(env["risk78"]) if idx == 1 else anchor
            np.testing.assert_array_equal(env["prediction"][rows], expected)
        sample = pd.read_csv("data/raw/sample_submission.csv", dtype={S.ID: str})
        saved = sample[[S.ID]].merge(test[[S.ID]].assign(prediction=env["prediction"]), on=S.ID)
        verify_v71(sample, test, saved)

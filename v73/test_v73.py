"""Numerical, split, and offline notebook checks for V73."""
import hashlib
import json
from pathlib import Path
from textwrap import dedent
import unittest

import nbformat
import numpy as np
import pandas as pd
import torch

from v64.model import pairs
from v70 import source as S
from v71.build import extract, INPUTS, MARKER, OLD, PIN
from .build import OUT, TRIAL, modify
from .model import TimeNet, combine, cox_loss, panel, predict, prepare, risk_sets


class SurvivalTest(unittest.TestCase):
    def setUp(self):
        self.t = np.array([365., 365., 365., 366., 730., 731., 900.])
        self.e = np.array([1, 1, 0, 1, 1, 1, 0])
        self.flags = np.array([[0, 0, 1, 0, 1, 1, 0]]).T

    def test_breslow_ties_and_gradient(self):
        sets, _ = risk_sets(self.t, self.e, self.flags)
        scores = torch.randn(7, 3, dtype=torch.double, requires_grad=True)
        actual = cox_loss(scores, sets)
        losses = []
        for group in (np.ones(7, bool), self.flags[:, 0] == 0, self.flags[:, 0] == 1):
            for i in np.flatnonzero(group & (self.e == 1)):
                k = int(self.t[i] > 365) + int(self.t[i] > 730)
                use = group & (self.t >= self.t[i])
                losses.append(torch.logsumexp(scores[use, k], 0) - scores[i, k])
        ref = torch.stack(losses).mean()
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                   torch.autograd.grad(ref, scores)[0])

    def test_readout_by_comparable_pair(self):
        _, share = risk_sets(self.t, self.e, self.flags)
        i, _ = pairs(self.t, self.e)
        expected = np.bincount(np.searchsorted([365, 730], self.t[i]), minlength=3) / len(i)
        np.testing.assert_allclose(share.numpy(), expected)

    def test_constant_strata_and_invalid_inputs(self):
        sets, _ = risk_sets(self.t, self.e, np.zeros_like(self.flags))
        self.assertEqual(len(sets), 1)
        for t, e in ((self.t, self.e*0), (self.t*0, self.e), (self.t, self.e*2),
                     (np.ones(7), np.ones(7))):
            with self.assertRaises(ValueError):
                risk_sets(t, e, self.flags)

    def test_batched_views_agree(self):
        net = TimeNet(5).eval()
        x = torch.randn(4, 31, 5)
        torch.testing.assert_close(net(x), torch.stack([net(row) for row in x]))
        self.assertEqual(net(x).shape, (4, 31, 3))

    def test_train_only_scaling_and_masks(self):
        x = pd.DataFrame(np.arange(160).reshape(40, 4),
                         columns=["mean_ecog", "mean_SCORE1", "weight_change", "burden_last"])
        _, a, group = prepare(x, x.iloc[:2])
        _, b, _ = prepare(x, pd.concat([x.iloc[:2], x*1000]))
        torch.testing.assert_close(a, b[:2])
        np.testing.assert_array_equal(group.numpy(), [0, 1, 2, 1])

    def test_alignment_permutation_and_random_state(self):
        rng = np.random.default_rng(73)
        x = pd.DataFrame(rng.normal(size=(40, 3)), columns=["age", "mean_SCORE1", "mean_RR"])
        z = x.iloc[30:]
        x = x.iloc[:30]
        y = pd.DataFrame({"PROGRESSDAY": np.arange(100, 130), "PROGRESS": np.arange(30)%2})
        f = pd.DataFrame({"monitored": np.arange(30)%2})
        state = torch.random.get_rng_state()
        first = predict(x, y, f, z, seeds=(41,), steps=3)
        other = predict(x, y, f, z.iloc[::-1], seeds=(41,), steps=3)
        np.testing.assert_allclose(first, other[:, ::-1], atol=1e-6)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        for case in ((x, y, f, x), (x, y.iloc[::-1], f, z), (x, y, f.iloc[::-1], z),
                     (x.assign(PROGRESS=1), y, f, z.assign(PROGRESS=1))):
            with self.assertRaises(ValueError):
                predict(*case)

    def test_route_and_ties(self):
        a = np.array([.1, .2, .3, .4, .5])
        r = [10, 1, 4, 3, 2]
        np.testing.assert_array_equal(combine(a, None, "registry"), a)
        np.testing.assert_allclose(combine(a, r, "trial"), [.4, .2, .6, .8, 1.])
        np.testing.assert_allclose(combine(a[:4], [4, 1, 2, 3], "trial"), [.375, .375, .75, 1.])
        with self.assertRaises(ValueError):
            combine(a, [1., np.nan], "trial")


class OfflineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((OUT / "kernel-metadata.json").read_text())
        book = nbformat.read(OUT / cls.meta["code_file"], as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, cell.id, "exec")
                assert not cell.outputs
        cls.code = extract(book.cells[1].source)
        cls.extra = cls.code.split("# V73 trial model\n")[1].split(MARKER)[0]

    def test_pinned_offline_scorer(self):
        self.assertTrue(self.meta["is_private"])
        self.assertFalse(self.meta["enable_internet"])
        for k, v in INPUTS.items():
            self.assertEqual(self.meta[k], v)
        self.assertEqual(self.extra.strip(), Path(__file__).with_name("model.py").read_text().strip())
        original = self.code.replace("# V73 trial model\n" + self.extra, "").replace(TRIAL, OLD)
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), PIN)
        self.assertEqual(modify(original), self.code)
        with self.assertRaises(ValueError):
            modify(original + " ")

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "requires competition preview")
    def test_embedded_branch_on_preview(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, recency_table=S.recency_table,
                   landmark_table=S.landmark_table, stages={}, z={}, prediction=np.full(len(test), np.nan))
        exec(self.extra, env)
        for idx, rows in test.groupby("STUDYTYPE").indices.items():
            patients, visits = S.patient_subset(test, tables, rows)
            anchor = S.rank01(np.arange(len(rows)))
            env.update(patients=patients, visits=visits, study={1:"trial", 2:"registry"}[idx],
                       rows=rows, day99_final=lambda *_: anchor)
            exec(dedent(TRIAL), env)
            if idx == 2:
                np.testing.assert_array_equal(env["prediction"][rows], anchor)
            else:
                self.assertGreater(np.ptp(env["trial_risk"]), 0)
        self.assertTrue(np.isfinite(env["prediction"]).all())

    @unittest.skipUnless(Path("data/raw/train.csv").is_file(), "requires competition training set")
    def test_patient_local_features_and_strata(self):
        from v63.panel import compute_domain_flags
        base, tabs = S.load_split("data/raw", "train")
        x, f = panel(base, tabs, S.recency_table, S.landmark_table)
        pd.testing.assert_frame_equal(f, compute_domain_flags(base, tabs))
        rows = np.arange(0, len(base), 7)
        sub, visits = S.patient_subset(base, tabs, rows)
        z, _ = panel(sub.drop(columns=S.TARGETS).assign(STUDYTYPE=1), visits,
                     S.recency_table, S.landmark_table)
        pd.testing.assert_frame_equal(x.loc[z.index], z)

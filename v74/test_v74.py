"""Regression checks for the research model, evaluation and private notebook."""
import json
from pathlib import Path
from textwrap import dedent
import unittest
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from v64.model import concordance, pairs
from v70 import source as S
from v71.build import INPUTS, MARKER, extract, read_anchor
from .build import OUT, TRIAL, modify
from .evaluate import breakdown, cv_interval, features, stress_mix
from .model import FEATURES, DEVICE, FUNCTION, combine, fit_heads, matrices, objective, predict, risk_groups
from .reference import reconstruct, splits


class ModelTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(74)
        self.x = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
        self.y = pd.DataFrame({"PROGRESSDAY": 120 + np.arange(60)//3, "PROGRESS": np.arange(60)%3 != 0})
        self.flags = pd.DataFrame({"therapy2": np.arange(60)%2 == 1, "constant": True})

    def test_breslow_relative_loss_and_gradient(self):
        sets = risk_groups(self.y, self.flags)
        self.assertEqual(len(sets), 3)
        t, e = self.y.to_numpy().T
        t, e = t.astype(float), e.astype(bool)
        r = torch.randn(60, dtype=torch.double, requires_grad=True)
        values = []
        for flag in (np.ones(60, bool), self.flags.therapy2.to_numpy(), ~self.flags.therapy2.to_numpy()):
            terms = []
            for i in np.flatnonzero(e & flag):
                at_risk = flag & (t >= t[i])
                terms.append(torch.log(r[at_risk].exp().mean()) - r[i])
            values.append(torch.stack(terms).mean())
        robust = .5*(values[0]+.04*torch.log((torch.stack(values[1:])/.04).exp().mean()))
        actual = objective(r, sets, True)
        torch.testing.assert_close(actual, robust)
        torch.testing.assert_close(objective(r, sets, False), values[0])
        torch.testing.assert_close(torch.autograd.grad(actual, r)[0], torch.autograd.grad(robust, r)[0])
        torch.testing.assert_close(objective(r+20, sets, True), actual)
        for y in (self.y.assign(PROGRESSDAY=99), self.y.assign(PROGRESS=0)):
            with self.assertRaises(ValueError):
                risk_groups(y, self.flags)

    def test_fold_scaling_and_suppression(self):
        x = self.x.copy()
        x.loc[10:, "META"] = np.nan
        x["LOC"] = 10.
        z = x.iloc[:2]
        train, test = matrices(x, z)
        _, alt = matrices(x, pd.concat([z, x*1e6]))
        torch.testing.assert_close(test, alt[:2])
        self.assertTrue(torch.isfinite(train).all())
        self.assertEqual(train[:, [2, 3]].abs().max().item(), 0)
        fit, target = x.iloc[:50], x.iloc[50:].copy()
        def infer(data):
            return fit_heads(fit, self.y.iloc[:50], self.flags.iloc[:50], data, steps=3)
        state = torch.random.get_rng_state()
        a = infer(target)
        target[list(DEVICE)] = np.nan
        b = infer(target.iloc[::-1])
        target[list(FUNCTION)] = np.nan
        c = infer(target)
        torch.testing.assert_close(state, torch.random.get_rng_state())
        for head in a:
            np.testing.assert_allclose(a[head][1], b[head][0, ::-1], atol=1e-6)
            np.testing.assert_allclose(a[head][2], c[head][0], atol=1e-6)

    def test_reject_leakage_and_misalignment(self):
        target = self.x.set_axis(range(60, 120))
        for x, y, flags, z in ((self.x, self.y, self.flags, self.x),
                               (self.x, self.y[::-1], self.flags, target),
                               (self.x, self.y, self.flags[::-1], target),
                               (self.x.assign(PROGRESS=0), self.y, self.flags, target)):
            with self.assertRaises(ValueError):
                fit_heads(x, y, flags, z, steps=1)

    def test_selection_sees_only_inner_holdouts(self):
        seen = []
        def heads(x, y, flags, z):
            self.assertTrue(x.index.intersection(z.index).empty)
            self.assertTrue(x.index.equals(y.index))
            seen.append(z.index)
            return {name: np.tile(direction*z.index.to_numpy(), (3, 1))
                    for name, direction in (("ridge", -1), ("net", 1))}
        with patch("v74.model.fit_heads", heads):
            _, choice = predict(self.x, self.y, self.flags, self.x.set_axis(range(60, 120)))
        np.testing.assert_array_equal(np.sort(np.concatenate(seen[:-1])), self.x.index)
        self.assertEqual(len(seen), 4)
        self.assertEqual(choice, "ridge")

    def test_routes_and_pair_masks(self):
        a, b = np.arange(60)/60, np.arange(60)[::-1]
        np.testing.assert_array_equal(combine(a, None, "registry"), a)
        np.testing.assert_allclose(combine(a, b, "trial"), 30.5/60)
        with self.assertRaises(ValueError):
            combine(a, [np.nan]*60, "trial")
        ij = pairs(*self.y.to_numpy(dtype=int).T)
        groups = breakdown(ij, self.y, self.flags, a, b, "test").set_index("group")
        self.assertNotIn("constant=0", groups.index)
        self.assertEqual(groups.loc[["therapy2=0", "therapy2=1", "therapy2_cross"], "pairs"].sum(), len(ij[0]))
        mix = stress_mix((ij, a, b), self.flags).set_index("therapy2_share")
        self.assertAlmostEqual(mix.loc[.5, "baseline"], concordance(ij, a))
        self.assertAlmostEqual(mix.loc[1., "delta"], groups.loc["therapy2=1", "delta"])
        block = (np.arange(60), (ij, a, b))
        # Direct resampling keeps event/censor comparisons on the same day.
        draws = np.random.default_rng(7404).multinomial(60, np.full(60, 1/60), size=25)
        direct = []
        for mult in draws:
            idx = np.repeat(np.arange(60), mult)
            part = pairs(*self.y.iloc[idx].to_numpy(dtype=int).T)
            direct.append(concordance(part, b[idx]) - concordance(part, a[idx]))
        np.testing.assert_allclose(cv_interval(60, [block]*2, draws=25),
                                   np.quantile(direct, [.025, .975]))


class NotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((OUT / "kernel-metadata.json").read_text())
        book = nbformat.read(OUT / cls.meta["code_file"], as_version=4)
        nbformat.validate(book)
        for c in book.cells:
            if c.cell_type == "code":
                compile(c.source, c.id, "exec")
                assert not c.outputs
        cls.code = extract(book.cells[1].source)
        cls.extra = cls.code.split("# V74 trial model\n")[1].split(MARKER)[0]

    def test_reviewed_offline_source(self):
        self.assertTrue(self.meta["is_private"])
        self.assertFalse(self.meta["enable_internet"])
        for k, v in INPUTS.items():
            self.assertEqual(self.meta[k], v)
        self.assertEqual(self.code, modify(read_anchor()))
        self.assertEqual(self.extra.strip(), Path(__file__).with_name("model.py").read_text().strip())
        with self.assertRaises(ValueError):
            modify(read_anchor() + " ")

    @unittest.skipUnless(Path("artifacts/v70/screen_a/parts").is_dir(), "archived quick folds")
    def test_fold_archive_and_query_isolation(self):
        base, tabs = S.load_split("data/raw", "train")
        seen = []
        class CheckedSplit(Exception):
            pass

        def check(fit, history, query, visits, votes):
            self.assertTrue(query.STUDYTYPE.eq(1).all())
            self.assertFalse(set(S.TARGETS).intersection(query.columns))
            self.assertTrue(set(fit.USUBJID).isdisjoint(query.USUBJID))
            for table in visits.values():
                self.assertTrue(set(table.USUBJID).issubset(query.USUBJID))
            for table in history.values():
                self.assertTrue(set(table.USUBJID).issubset(fit.USUBJID))
            seen.extend(query.USUBJID)
            raise CheckedSplit

        with patch("v74.reference.trial_votes", check):
            for job in splits(base):
                with self.assertRaises(CheckedSplit):
                    reconstruct(base, tabs, *job)
        self.assertEqual(len(seen), 2*len(base))
        self.assertTrue(pd.Series(seen).value_counts().eq(2).all())

    @unittest.skipUnless(Path("data/raw/train.csv").is_file(), "local competition data")
    def test_patient_features_are_local(self):
        from v63.panel import compute_domain_flags
        base, tabs = S.load_split("data/raw", "train")
        x, f = features(base, tabs)
        pd.testing.assert_frame_equal(f, compute_domain_flags(base, tabs))
        sub, tables = S.patient_subset(base, tabs, np.arange(0, len(base), 5))
        for name in ("QS1", "QS2", "ECG"):
            tables[name] = tables[name].iloc[:0]
        z, _ = features(sub.drop(columns=S.TARGETS).assign(STUDYTYPE=1), tables)
        pd.testing.assert_frame_equal(x.loc[z.index], z)
        with self.assertRaises(ValueError):
            features(base, {**tabs, "VS": tabs["VS"].assign(VSTESTDAY=100)})

    @unittest.skipUnless(Path("data/raw/test.csv").is_file(), "local competition preview")
    def test_embedded_preview(self):
        train, tabs = S.load_split("data/raw", "train")
        test, tables = S.load_split("data/raw", "test")
        model = S.StackedBlend()
        model.layout = {k: list(v) for k, v in tabs.items()}
        env = dict(train=train, tabs=tabs, model=model, ID=S.ID, recency_table=S.recency_table,
                   landmark_table=S.landmark_table, stages={}, z={}, prediction=np.full(len(test), np.nan),
                   threadpool_limits=threadpool_limits)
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

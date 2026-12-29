"""Visit preparation, masked learning, censoring, isolation and notebook parity."""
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

from v64.model import pairs
from v70 import source as S
from v71.build import INPUTS, MARKER, extract, read_anchor
from v74.model import FEATURES, combine
from .build import OUT, TRIAL, embedded, modify
from .model import (CHANNELS, MAX_DAYS, VISIT_COLUMNS, VISIT_LAYOUT, VisitEncoder,
                    masked_loss, prepare_visits, pretrain, survival_indices,
                    survival_loss, v76_predict, visit_frame)


def toy_data():
    rng = np.random.default_rng(7603)
    n = 44
    x = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    raw = np.full((n, MAX_DAYS, len(CHANNELS)+1), np.nan)
    raw[:-1, :3, 0] = [0, 30, 90]
    raw[:-1, :3, 1:5] = rng.normal(size=(n-1, 3, 4))
    x = x.join(pd.DataFrame(raw.reshape(n, -1), columns=VISIT_COLUMNS))
    y = pd.DataFrame({"PROGRESSDAY": np.arange(36)+110, "PROGRESS": np.arange(36)%2})
    return x.iloc[:36], y, x.iloc[36:]


class VisitTest(unittest.TestCase):
    def test_group_sort_padding_and_landmark(self):
        tabs = {k: pd.DataFrame(columns=["USUBJID", day, *cols], dtype=float)
                for k, day, cols in VISIT_LAYOUT}
        ids = pd.Index(["b", "a", "missing"])
        tabs["ECOG"] = pd.DataFrame({"USUBJID": ["a"]*5 + ["b"]*16,
                                     "ECOGDAY": [99, 10, 10, -45, -46] + list(range(16)),
                                     "ECOG": [2, 0, 1, 1, 2] + [2]*16})
        tabs["VS"] = pd.DataFrame({"USUBJID": ["a"], "VSTESTDAY": [10], "HRTRATE": [70]})
        frame = visit_frame(ids, tabs)
        self.assertEqual(frame.loc["a", "visit_1_ECOG"], .5)
        self.assertEqual(frame.loc["a", "visit_1_HRTRATE"], 70.)
        self.assertTrue(frame.loc["missing"].isna().all())
        self.assertEqual(frame.loc["b", "visit_11_day"], 15)
        np.testing.assert_array_equal(frame.loc["a", ["visit_0_day", "visit_1_day", "visit_2_day"]], [-45, 10, 99])
        pd.testing.assert_frame_equal(frame.loc[["a"]], visit_frame(pd.Index(["a"]), tabs))
        tabs["VS"]["VSTESTDAY"] = 100
        with self.assertRaises(ValueError):
            visit_frame(ids, tabs)

    def test_supported_channels_and_training_only_scaling(self):
        x, _, z = toy_data()
        a, b = prepare_visits(x, z)
        c, d = prepare_visits(x, pd.concat([z, z*10000]))
        for u, v in zip(a, c):
            torch.testing.assert_close(u, v)
        for u, v in zip(b, d):
            torch.testing.assert_close(u, v[:len(z)])
        self.assertFalse(b[1][:, :, 4:].any())
        self.assertFalse(b[1][-1].any())
        self.assertEqual(float(b[0][-1].abs().sum()), 0.)

    def test_masked_values_invisible_and_padding_finite(self):
        x, _, z = toy_data()
        _, batch = prepare_visits(x, z)
        values, observed, days = batch
        enc = VisitEncoder().eval()
        hidden = torch.zeros_like(observed)
        hidden[:, 0, 0] = True
        visible = observed & ~hidden
        valid = observed.any(-1)
        before = enc(values, visible, days, valid)
        after = enc(values + hidden*99, visible, days, valid)
        torch.testing.assert_close(before, after)
        self.assertTrue(torch.isfinite(before).all())
        self.assertEqual(float(before[-1].detach().abs().sum()), 0.)
        loss = masked_loss(enc, batch, hidden)
        expected = torch.nn.functional.smooth_l1_loss(
            enc.decode(before)[hidden & observed], values[hidden & observed])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(float(enc.project.weight.grad.abs().sum()), 0.)
        self.assertEqual(masked_loss(enc, batch, ~observed).item(), 0.)

    def test_ties_and_pair_gradient(self):
        t = np.array([120, 120, 120, 130, 135, 159])
        e = np.array([1, 0, 1, 1, 0, 1])
        y = pd.DataFrame({"PROGRESSDAY": t, "PROGRESS": e})
        r = torch.randn(len(t), dtype=torch.double, requires_grad=True)
        idx = survival_indices(y, "cpu")
        i, j = pairs(t, e)
        np.testing.assert_array_equal(idx[-2], i)
        np.testing.assert_array_equal(idx[-1], j)
        cox = torch.stack([torch.logsumexp(r[t >= t[k]], 0)-r[k] for k in np.flatnonzero(e)]).mean()
        expected = .5*(cox + torch.log1p(torch.exp(r[j]-r[i])).mean())
        actual = survival_loss(r, idx)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, r)[0], torch.autograd.grad(expected, r)[0])
        for bad in (y.assign(PROGRESS=0), y.assign(PROGRESSDAY=99), y.assign(PROGRESS=2)):
            with self.assertRaises(ValueError):
                survival_indices(bad, "cpu")

    def test_fit_isolation_reproducibility_and_controls(self):
        x, y, z = toy_data()
        opts = dict(seeds=(76,), pre_steps=3, steps=4)
        state = torch.random.get_rng_state()
        with patch("v76.model.pretrain", wraps=pretrain) as fit:
            out = v76_predict(x, y, z, controls=True, **opts)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(len(fit.call_args.args[1][0]), len(x))
        self.assertEqual(set(out), {"pretrained", "scratch", "static", "means"})
        self.assertTrue(np.isfinite(np.stack(list(out.values()))).all())
        torch.testing.assert_close(state, torch.random.get_rng_state())
        other = v76_predict(x, y, z.iloc[::-1], **opts)
        np.testing.assert_allclose(out["pretrained"], other["pretrained"][::-1], atol=1e-6)
        zero = v76_predict(x, y, z, seeds=(76,), pre_steps=0, steps=4)
        np.testing.assert_allclose(out["scratch"], zero["pretrained"])
        for labels, target in ((y.iloc[::-1], z), (y, x), (y, z.assign(PROGRESS=0))):
            with self.assertRaises(ValueError):
                v76_predict(x, labels, target, **opts)


class OfflineTest(unittest.TestCase):
    def test_pinned_scorer(self):
        meta = json.loads((OUT / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertFalse(meta["enable_internet"])
        self.assertTrue(meta["enable_gpu"])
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
        self.assertEqual(code.split("# V76 trial model\n")[1].split(MARKER)[0].strip(), embedded().strip())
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
                heads = v76_predict(env["source"], env["labels"], env["target"], device=env["device"])
                self.assertGreater(np.ptp(heads["pretrained"]), 0)
                np.testing.assert_allclose(env["trial_risk"], heads["pretrained"])
                np.testing.assert_array_equal(env["prediction"][rows], combine(anchor, heads["pretrained"], "trial"))
        self.assertTrue(np.isfinite(env["prediction"]).all())

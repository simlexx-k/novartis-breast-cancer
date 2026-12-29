"""Synthetic and packaging checks. No competition data required."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from v63.inference import CLIN_BASE
from v64.aft import ScaleAFT, FAMILIES, event_grid
from v64.build import notebook
from v64.benchmark import paired
from v64.model import PANEL, TREE_SEEDS, combine, matrices, pairs, predict
from v64.trees import exposure, solve, tree_risk, symmetric_step, split_bank


class ModelTests(unittest.TestCase):
    def setUp(self):
        pool = threadpool_limits(limits=1)
        self.addCleanup(pool.restore_original_limits)
        self.rng = np.random.default_rng(46)

    def test_censored_objective_gradients(self):
        x = self.rng.normal(size=(60, 3))
        g = x[:, :2]
        e = self.rng.integers(0, 2, len(x))
        y = self.rng.normal(6., .4, len(x))
        for family in FAMILIES:
            for scale in (None, 1.):
                for mixture in (False, True):
                    m = ScaleAFT(family, .12, scale, mixture)
                    theta = self.rng.normal(0., .1, 5+3*int(scale is not None)+8*mixture)
                    theta[0] = 6.
                    def obj(v):
                        return m.objective(v, x, g, y, e)
                    err = check_grad(lambda v: obj(v)[0], lambda v: obj(v)[1], theta)
                    self.assertLess(err, 2e-5, (family, scale, mixture))

    def test_scale_recovery_and_monotonicity(self):
        x = self.rng.normal(size=(800, 2))
        time = np.exp(5.8 + .2*x[:, 1] + np.exp(.45*np.tanh(x[:, 0]))*self.rng.normal(size=len(x)))
        t = np.minimum(time, 780.)
        e = (time <= 780.).astype(float)
        for mix in (False, True):
            m = ScaleAFT("lognormal", .05, .03, mix).fit(x, x, t, e)
            self.assertGreater(m.theta_[4], .35)
            s = m.survival(x[:20], x[:20], np.geomspace(.01, 1e6, 100))
            self.assertTrue(((s >= 0) & (s <= 1)).all())
            self.assertTrue((np.diff(s, axis=1) <= 1e-12).all())
            self.assertTrue(np.isfinite(m.log_likelihood(x, x, t, e)).all())

    def test_km_censor_ties_and_exposure(self):
        t = np.array([1., 1., 2., 5.])
        e = np.array([1., 0., 1., 0.])
        times, weights = event_grid(t, e)
        np.testing.assert_array_equal(times, [1, 2])
        np.testing.assert_allclose(weights, [.4, .6])
        np.testing.assert_array_equal(pairs(t, e), [[0, 0, 0, 2], [1, 2, 3, 3]])
        np.testing.assert_equal(exposure(t, np.array([0., 1., 3.])),
                                [[1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 2, 2]])

    def test_newton_solution_and_symmetric_splits(self):
        stats = np.array([4., 2., 3., -.2, 2., 20.])
        gain, update = solve(stats, .5)
        expected = np.linalg.solve([[3.5, -.2], [-.2, 4.]], [4., 2.])
        np.testing.assert_allclose(update, expected)
        self.assertAlmostEqual(gain, expected @ [4., 2.])
        x = np.repeat([[0,0],[0,1],[1,0],[1,1]], 20, axis=0)
        bank, query = split_bank(x, x[::-1], 10)
        stats = np.tile([0., 0., 1., 0., 1., 1.], (len(x), 1))
        stats[:, 0] = 2*x[:, 0]+x[:, 1]-1.5
        tr, te = symmetric_step(stats, bank, query, 1., 10)
        np.testing.assert_allclose(te, tr[::-1])
        np.testing.assert_allclose(tr[:, 0], stats[:, 0]*20/21)

    def test_tree_query_isolation(self):
        x = self.rng.normal(size=(200, 4))
        t = np.exp(6. - x[:, 0] + self.rng.normal(size=len(x)))
        e = (t <= 700).astype(float)
        t = np.minimum(t, 700)
        grid = event_grid(t, e)
        for mode in (True, False):
            a = tree_risk(x, x[:5], t, e, grid, varying=mode, rounds=20)
            b = tree_risk(x, np.vstack([x[:5], x[1]*1e6]), t, e, grid, varying=mode, rounds=20)
            np.testing.assert_allclose(a, b[:5])
            self.assertGreater(np.std(a), .001)

    def test_noqs_panel_and_fold_scaling(self):
        self.assertEqual(len(PANEL), 51)
        self.assertFalse(any(c.startswith("q_") for c in PANEL))
        x = pd.DataFrame(self.rng.normal(size=(50, len(PANEL))), columns=PANEL)
        z = x.iloc[:3].copy()
        a = matrices(x, z)
        z.iloc[0] = 1e9
        z["q_SCORE1_mean"] = -1e9
        b = matrices(x, z)
        for u, v in zip(a, b):
            np.testing.assert_equal(u[1:], v[1:])

    def test_within_study_ties_and_alignment(self):
        study = pd.Series([1,2,1,2,1], index=list("abcde"))
        heads = pd.DataFrame({f"{name}_{i}":[3, 40, 3, 60, 0]
                              for name, n in [("mix", len(FAMILIES)), ("tree", len(TREE_SEEDS))]
                              for i in range(n)}, index=study.index)
        result = combine(heads, study)
        np.testing.assert_allclose(result.v64, [2/3, .25, 2/3, .75, 1/6])
        with self.assertRaises(ValueError):
            combine(heads, study[::-1])
        heads.loc["b"] = -300
        self.assertTrue(combine(heads, study).loc[study==1].equals(result.loc[study==1]))

    def test_recipe_parity_with_controls(self):
        x = pd.DataFrame(self.rng.normal(size=(144, 4)), columns=CLIN_BASE[:4])
        labels = pd.DataFrame(dict(PROGRESSDAY=100+np.exp(self.rng.normal(6., .9, 120)),
                                   PROGRESS=np.arange(120)%2))
        tr, te = x.iloc[:120], x.iloc[120:]
        study = pd.Series(2, index=te.index)
        with patch("v64.model.TREE_SEEDS", (64,)):
            a, info, _ = predict(tr, labels, te, study)
            b, check, _ = predict(tr, labels, te, study, controls=True)
        pd.testing.assert_series_equal(a.v64, b.v64)
        self.assertEqual(info, check)
        with self.assertRaises(ValueError):
            predict(tr, labels.iloc[::-1], te, study)

    def test_paired_resampling_reuses_patient_counts(self):
        from v63.__main__ import paired_bootstrap_ci
        p = pd.DataFrame({"PROGRESSDAY": np.arange(100, 180), "PROGRESS": np.arange(80)%2})
        frames, reference = [], []
        for seed in (1, 2):
            for k, idx in enumerate(np.split(self.rng.permutation(len(p)), 2)):
                a = pd.DataFrame(dict(v64=self.rng.normal(size=40), no_scale=self.rng.normal(size=40),
                                      seed=seed, fold=k), index=idx)
                i, j = pairs(p.PROGRESSDAY.to_numpy()[idx], p.PROGRESS.to_numpy()[idx])
                frames.append(a)
                reference.append(dict(ids=idx, i=i, j=j, df=a))
        expected = paired_bootstrap_ci(reference, "v64", "no_scale", draws=100, seed=64002)
        actual = paired(pd.concat(frames), p, 100).iloc[0]
        np.testing.assert_allclose(actual[["gain", "lo", "hi"]].to_numpy(float), expected)

    def test_offline_notebook(self):
        env = {}
        for cell in notebook()["cells"][1:-1]:
            source = "".join(cell["source"])
            self.assertNotIn("from v63", source)
            self.assertNotIn("from v64", source)
            exec(source, env)
        self.assertEqual(env["PANEL"], PANEL)
        self.assertEqual(env["TREE_SEEDS"], TREE_SEEDS)


if __name__ == "__main__":
    unittest.main()

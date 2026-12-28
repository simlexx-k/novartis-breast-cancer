"""Unit tests for V63: exact gradients, synthetic mixture recovery, day-99 & isolation."""
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from v63.mixture import (
    GammaFrailtyWeibull,
    LatentMixtureAFT,
    NewtonBoostedMixture,
    SingleAFT,
    _component_ll_and_grads,
)
from v63.panel import CORE_CLIN, FitFoldScaler, MEAS_CLIN, build_features


def _cindex(t, e, r):
    t = np.asarray(t, float)
    e = np.asarray(e, bool)
    r = np.asarray(r, float)
    ti, ri = t[e], r[e]
    diff_t = t[None, :] - ti[:, None]
    comp = (diff_t > 0) | ((diff_t == 0) & (~e[None, :]))
    diff_r = ri[:, None] - r[None, :]
    conc = (diff_r > 0) + 0.5 * (diff_r == 0)
    return float(conc[comp].mean())


class TestV63Math(unittest.TestCase):
    def test_component_gradients_finite_difference(self):
        rng = np.random.default_rng(42)
        n = 40
        y = rng.normal(6.2, 0.9, n)
        e = rng.integers(0, 2, n).astype(float)
        mu = rng.normal(6.0, 0.4, n)
        u = -0.15
        eps = 1e-6

        for fam in ("weibull", "lognormal", "loglogistic"):
            ll0, log_s, d_mu, d_u = _component_ll_and_grads(fam, y, e, mu, u)
            self.assertTrue(np.all(np.isfinite(ll0)))
            self.assertTrue(np.all(log_s <= 1e-12))
            # Check d_u
            lp, _, _, _ = _component_ll_and_grads(fam, y, e, mu, u + eps)
            lm, _, _, _ = _component_ll_and_grads(fam, y, e, mu, u - eps)
            fd_u = (lp.sum() - lm.sum()) / (2 * eps)
            self.assertAlmostEqual(d_u.sum(), fd_u, places=5, msg=f"{fam} d_u mismatch")
            # Check d_mu and positive curvature h_mu elementwise
            _, _, _, _, h_mu = _component_ll_and_grads(fam, y, e, mu, u, return_hess=True)
            self.assertTrue(np.all(h_mu >= -1e-12), f"{fam} negative Hessian")
            for idx in (0, 5, 17, 39):
                mp = mu.copy()
                mm = mu.copy()
                mp[idx] += eps
                mm[idx] -= eps
                lmp, _, dmp, _ = _component_ll_and_grads(fam, y, e, mp, u)
                lmm, _, dmm, _ = _component_ll_and_grads(fam, y, e, mm, u)
                fd = (lmp[idx] - lmm[idx]) / (2 * eps)
                fd_h = -(dmp[idx] - dmm[idx]) / (2 * eps)
                self.assertAlmostEqual(d_mu[idx], fd, places=5, msg=f"{fam} d_mu[{idx}] mismatch")
                self.assertAlmostEqual(h_mu[idx], fd_h, places=4, msg=f"{fam} h_mu[{idx}] mismatch")

    def test_newton_boosted_mixture_and_const_gate(self):
        rng = np.random.default_rng(99)
        n, p = 500, 6
        X = rng.normal(size=(n, p))
        z = (rng.uniform(size=n) < expit(1.8 * X[:, 0] * X[:, 1])).astype(int)
        y = np.where(z == 1, 5.2, 7.0) - 0.35 * X[:, 2] + rng.normal(0.0, 0.5, n)
        t = np.exp(y)
        c = np.exp(rng.uniform(5.0, 8.0, n))
        to, eo = np.minimum(t, c), (t <= c).astype(float)
        tr, te = slice(0, 350), slice(350, 500)

        # Constant-gate linear mixture must not crash and must return valid vector
        mc = LatentMixtureAFT("weibull", use_gate_cov=False, em_iters=5, init_quantiles=(0.5,)).fit(
            X[tr], X[tr], to[tr], eo[tr]
        )
        pc = mc.predict(X[te], X[te], "cdf")
        self.assertEqual(pc.shape, (150,))
        self.assertTrue(np.all(np.isfinite(pc)))

        # Newton-boosted mixture detects nonlinear interaction better than homogeneous linear AFT
        hom = SingleAFT("lognormal", l2=0.05).fit(X[tr], to[tr], eo[tr])
        bm = NewtonBoostedMixture("lognormal", is_mixture=True, n_rounds=100, lr=0.06,
                                  max_depth=2, min_leaf=15, l2_leaf=18.0, l2_gate_leaf=2.0, seed=0)
        out = bm.fit_predict_components(X[tr], to[tr], eo[tr], X[te])
        self.assertTrue(np.all(np.isfinite(out["cdf"])))
        self.assertGreater(bm.raw_ll_gain_, 0.1)
        self.assertGreater(_cindex(to[te], eo[te], out["cdf"]),
                           _cindex(to[te], eo[te], hom.predict(X[te], "cdf")) + 0.005)

    def test_mixture_joint_gradient_finite_difference(self):
        rng = np.random.default_rng(7)
        n, px, pg = 50, 4, 3
        X = rng.normal(size=(n, px))
        G = rng.normal(size=(n, pg))
        y = rng.normal(6.3, 1.0, n)
        e = rng.integers(0, 2, n).astype(float)
        eps = 1e-6

        for fam in ("weibull", "lognormal", "loglogistic"):
            for mode in ("shared", "shrink"):
                m = LatentMixtureAFT(family=fam, delta_mode=mode, use_gate_cov=True)
                p_dim = 5 + px + (px if mode != "shared" else 0) + pg
                params = rng.normal(0.0, 0.25, p_dim)
                params[0] = 5.5
                params[1] = 0.2
                f0, grad = m._neg_penalized_ll(params, X, G, y, e, 0.0)
                self.assertTrue(np.isfinite(f0))
                fd = np.zeros_like(params)
                for j in range(p_dim):
                    pp, pm = params.copy(), params.copy()
                    pp[j] += eps
                    pm[j] -= eps
                    fp, _ = m._neg_penalized_ll(pp, X, G, y, e, 0.0)
                    fm, _ = m._neg_penalized_ll(pm, X, G, y, e, 0.0)
                    fd[j] = (fp - fm) / (2 * eps)
                max_err = float(np.max(np.abs(grad - fd)))
                self.assertLess(max_err, 1e-5, f"{fam}/{mode} max grad err={max_err}")

    def test_frailty_fit_and_survival_monotone(self):
        rng = np.random.default_rng(13)
        n, p = 300, 4
        X = rng.normal(size=(n, p))
        t_true = np.exp(6.0 - 0.5 * X[:, 0] + rng.gumbel(scale=0.7, size=n))
        c = np.exp(rng.normal(6.6, 0.6, n))
        t = np.minimum(t_true, c)
        e = (t_true <= c).astype(float)
        m = GammaFrailtyWeibull().fit(X, t, e)
        yg = np.linspace(1.0, 9.0, 50)
        s = m.survival(X[:5], yg)
        self.assertTrue(np.all(np.diff(s, axis=1) <= 1e-12))
        self.assertGreater(_cindex(t, e, m.predict(X, "cdf")), 0.65)

    def test_mixture_recovers_latent_subgroups(self):
        rng = np.random.default_rng(2026)
        n, p = 800, 5
        X = rng.normal(size=(n, p))
        # Latent fast-progressor subgroup driven by X[:, 0] and X[:, 1]
        eta = 1.6 * X[:, 0] - 1.2 * X[:, 1]
        z = (rng.uniform(size=n) < expit(eta)).astype(int)
        # Opposite slope or strong subgroup shift
        y_fast = 4.9 + 0.3 * X[:, 2] + rng.normal(0.0, 0.45, n)
        y_slow = 7.3 - 0.2 * X[:, 2] + rng.normal(0.0, 0.45, n)
        y_true = np.where(z == 1, y_fast, y_slow)
        t_true = np.exp(y_true)
        c = np.exp(rng.uniform(5.2, 8.2, n))
        t = np.minimum(t_true, c)
        e = (t_true <= c).astype(float)

        tr, te = slice(0, 550), slice(550, 800)
        hom = SingleAFT("lognormal", l2=0.02).fit(X[tr], t[tr], e[tr])
        mix = LatentMixtureAFT("lognormal", l2_beta=0.02, l2_delta=0.1, l2_gamma=0.05,
                               delta_mode="shrink").fit(X[tr], X[tr], t[tr], e[tr])
        c_hom = _cindex(t[te], e[te], hom.predict(X[te], "cdf"))
        c_mix = _cindex(t[te], e[te], mix.predict(X[te], X[te], "cdf"))
        self.assertGreater(mix.raw_ll_gain_, 0.1)
        self.assertGreater(mix.gap_, 1.5)
        self.assertGreater(mix.delta_[2], 0.1)
        self.assertGreater(mix.gamma_[0], 0.5)
        self.assertLess(mix.gamma_[1], -0.3)
        self.assertGreater(c_mix, c_hom + 0.008)

    def test_scaler_and_feature_isolation(self):
        # Synthetic minimal patients with missingness & unknown values
        base = pd.DataFrame({
            "USUBJID": ["a", "b", "c", "d"],
            "STUDYTYPE": [2, 2, 2, 1],
            "STAGEINITDAY": [-400.0, -1200.0, -90.0, -800.0],
            "MENOSTAT": [2.0, 1.0, np.nan, 2.0],
            "AGEGROUP": [3.0, 2.0, 4.0, 3.0],
            "STAGEINIT": [8.0, 3.0, 4.0, 8.0],
            "STAGEBSL": [8.0, 8.0, 8.0, 8.0],
            "META": [1.0, 1.0, 1.0, 1.0],
            "LOC": [1.0, 0.0, 1.0, 1.0],
            "METALOC1": [1, 0, 1, 0],
            "METALOC2": [0, 1, 0, 1],
            "METALOC3": [0, 0, 1, 0],
            "METALOC4": [0, 0, 0, 0],
            "METALOC5": [0, 0, 0, 0],
            "METALOC6": [0, 0, 0, 0],
            "RECSTATUS1": [0.0, 1.0, 0.0, 0.0],
            "RECSTATUS2": [1.0, 0.0, 1.0, 1.0],
            "RECSTATUS3": [1.0, 1.0, 1.0, 1.0],
            "HISTGRAD": [2.0, 3.0, 99.0, 2.0],
        })
        empty = {
            "VS": pd.DataFrame(columns=["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]),
            "ECOG": pd.DataFrame(columns=["USUBJID", "ECOGDAY", "ECOG"]),
            "ECG": pd.DataFrame(columns=["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
            "QS1": pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"]),
            "QS2": pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE4", "SCORE5"]),
            "PriorMED": pd.DataFrame(columns=["USUBJID", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
            "PriorRAD": pd.DataFrame(columns=["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]),
            "PriorSUR": pd.DataFrame(columns=["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"]),
        }
        feat = build_features(base, empty)
        self.assertTrue(np.isnan(feat.loc["c", "p_grade"]))
        scaler = FitFoldScaler(CORE_CLIN + MEAS_CLIN).fit(feat.iloc[:3])
        z_tr = scaler.transform(feat.iloc[:3])
        z_te = scaler.transform(feat.iloc[3:])
        self.assertTrue(np.all(np.isfinite(z_tr)))
        self.assertTrue(np.all(np.isfinite(z_te)))


if __name__ == "__main__":
    unittest.main()

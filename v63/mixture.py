"""Latent-Subgroup Mixture Survival & Continuous Frailty AFT models (V63).

All models work in residual log-time y = log(PROGRESSDAY - 99) and optimize exact
right-censored log-likelihoods with analytical gradients via multi-start damped
EM + L-BFGS-B joint refinement. Higher risk scores indicate earlier progression.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from threadpoolctl import threadpool_limits

LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)


def _softplus(x):
    return np.logaddexp(0.0, x)


def _component_ll_and_grads(family, y, e, mu, u, return_hess=False):
    """Exact log-likelihood, (d_mu, d_u), and optional positive curvature h_mu = -d2_mu.

    Parameters
    ----------
    family : {'weibull', 'lognormal', 'loglogistic'}
    y : (n,) array of log residual times
    e : (n,) array of event indicators in {0.0, 1.0}
    mu : (n,) array of locations
    u : float scalar log-scale (sigma = exp(u))
    return_hess : bool, whether to also return h_mu = -d^2 ll / d mu^2 (>= 0)

    Returns
    -------
    ll, log_s, d_mu, d_u[, h_mu]
    """
    u_c = float(np.clip(u, -3.0, 3.0))
    sigma = np.exp(u_c)
    inv_s = 1.0 / sigma
    z = (y - mu) * inv_s

    if family == "weibull":
        zc = np.clip(z, -30.0, 30.0)
        ez = np.exp(zc)
        log_s = -ez
        ll = e * (zc - u_c) - ez
        dz = e - ez
        h_z = ez
    elif family == "lognormal":
        log_phi = -0.5 * z * z - LOG_SQRT_2PI
        log_s = log_ndtr(-z)
        ll = e * (log_phi - u_c) + (1.0 - e) * log_s
        # Numerically safe inverse Mills ratio phi(-z) / Phi(-z)
        log_mills = np.clip(log_phi - log_s, -50.0, 50.0)
        mills = np.exp(log_mills)
        dz = -e * z - (1.0 - e) * mills
        # -d(dz)/dz = e + (1-e) * mills * (mills - z) >= 0 everywhere
        h_z = e + (1.0 - e) * np.clip(mills * (mills - z), 0.0, 20.0)
    elif family == "loglogistic":
        sp = _softplus(z)
        p = expit(z)
        log_s = -sp
        ll = e * (z - u_c) - (1.0 + e) * sp
        dz = e - (1.0 + e) * p
        h_z = (1.0 + e) * p * (1.0 - p)
    else:
        raise ValueError(f"Unknown family: {family}")

    d_mu = -dz * inv_s
    d_u = -e - z * dz
    if return_hess:
        h_mu = h_z * (inv_s * inv_s)
        return ll, log_s, d_mu, d_u, h_mu
    return ll, log_s, d_mu, d_u


def _component_survival(family, y_grid, mu, u):
    """Evaluate S_k(t | x) on y_grid (m,) for patients with location mu (n,)."""
    sigma = np.exp(float(np.clip(u, -3.0, 3.0)))
    z = (y_grid[None, :] - mu[:, None]) / sigma
    if family == "weibull":
        return np.exp(-np.exp(np.clip(z, -30.0, 30.0)))
    if family == "lognormal":
        return np.exp(np.clip(log_ndtr(-z), -700.0, 0.0))
    if family == "loglogistic":
        return expit(-z)
    raise ValueError(f"Unknown family: {family}")


def _km_event_cdf(t, e):
    """Right-censored Kaplan-Meier event CDF jumps on fit fold only."""
    t = np.asarray(t, float)
    e = np.asarray(e, float)
    order = np.argsort(t, kind="stable")
    ts, es = t[order], e[order]
    uniq = np.unique(ts[es == 1.0])
    if len(uniq) == 0:
        return np.array([np.median(t)]), np.array([1.0])
    surv = 1.0
    jumps = []
    for ut in uniq:
        at_risk = np.sum(ts >= ut)
        deaths = np.sum((ts == ut) & (es == 1.0))
        if at_risk <= 0:
            continue
        prev = surv
        surv *= (1.0 - deaths / at_risk)
        jumps.append(prev - surv)
    jumps = np.asarray(jumps, float)
    total = jumps.sum()
    if total <= 0:
        return uniq, np.full(len(uniq), 1.0 / len(uniq))
    return uniq, jumps / total


def _score_from_curve(surv_fn, t_eval, w_eval, t_rmst, y_med_grid):
    """Compute C-aligned CDF risk, -RMST, and -median from survival curve S(t|x)."""
    # 1. C-aligned expected event probability under fit-fold KM event distribution
    s_ev = surv_fn(np.log(t_eval))
    cdf_risk = (1.0 - s_ev) @ w_eval

    # 2. Negative restricted mean survival time via trapezoidal quadrature
    s_rm = surv_fn(np.log(t_rmst))
    rmst = np.trapezoid(s_rm, t_rmst)
    rmst_risk = -rmst

    # 3. Negative median survival time (linear interpolation where S crosses 0.5)
    s_md = surv_fn(y_med_grid)
    # s_md is non-increasing along grid; count grid points above 0.5
    above = np.sum(s_md >= 0.5, axis=1)
    idx_hi = np.clip(above, 1, len(y_med_grid) - 1)
    idx_lo = idx_hi - 1
    rows = np.arange(s_md.shape[0])
    s_lo, s_hi = s_md[rows, idx_lo], s_md[rows, idx_hi]
    frac = np.clip((s_lo - 0.5) / np.where(s_lo - s_hi > 1e-12, s_lo - s_hi, 1.0), 0.0, 1.0)
    y_med = y_med_grid[idx_lo] + frac * (y_med_grid[idx_hi] - y_med_grid[idx_lo])
    y_med = np.where(above == 0, y_med_grid[0], y_med)
    y_med = np.where(above == len(y_med_grid), y_med_grid[-1], y_med)
    median_risk = -y_med
    return dict(cdf=cdf_risk, rmst=rmst_risk, median=median_risk)


class SingleAFT:
    """Homogeneous K=1 parametric AFT control (Weibull / Log-Normal / Log-Logistic)."""

    def __init__(self, family="weibull", l2=0.05):
        self.family = family
        self.l2 = float(l2)

    def fit(self, X, t, e, sample_weight=None):
        X = np.asarray(X, float)
        t = np.asarray(t, float)
        e = np.asarray(e, float)
        n, p = X.shape
        y = np.log(np.maximum(t, 1e-3))
        w = np.ones(n, float) if sample_weight is None else np.asarray(sample_weight, float)
        w_sum = max(w.sum(), 1e-12)

        alpha0 = float(np.sum(w * y) / w_sum)
        u0 = float(np.clip(np.log(max(np.std(y), 0.25)), -1.5, 1.5))
        theta0 = np.concatenate(([alpha0, u0], np.zeros(p)))

        def obj(theta):
            alpha, u = theta[0], theta[1]
            beta = theta[2:]
            mu = alpha + X @ beta
            ll, _, d_mu, d_u = _component_ll_and_grads(self.family, y, e, mu, u)
            nll = -np.sum(w * ll) / w_sum
            pen = 0.5 * self.l2 * float(beta @ beta) + 0.005 * (u ** 2)
            g_alpha = -np.sum(w * d_mu) / w_sum
            g_u = -np.sum(w * d_u) / w_sum + 0.01 * u
            g_beta = -(X.T @ (w * d_mu)) / w_sum + self.l2 * beta
            return float(nll + pen), np.concatenate(([g_alpha, g_u], g_beta))

        bounds = [(None, None), (-2.5, 2.5)] + [(None, None)] * p
        with threadpool_limits(limits=1, user_api="blas"):
            res = minimize(obj, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 600, "ftol": 1e-11})
        self.alpha_ = float(res.x[0])
        self.u_ = float(res.x[1])
        self.beta_ = res.x[2:].copy()
        self.nll_ = float(res.fun)
        self.converged_ = bool(res.success)
        # Fit-fold survival evaluation grids
        self._init_grids(t, e)
        return self

    def _init_grids(self, t, e):
        t_ev, w_ev = _km_event_cdf(t, e)
        # Subsample evenly if many unique event times (keeps scoring instant)
        if len(t_ev) > 120:
            bins = np.quantile(t_ev, np.linspace(0, 1, 121))
            w_bin = np.zeros(120)
            idx = np.clip(np.searchsorted(bins, t_ev, side="right") - 1, 0, 119)
            np.add.at(w_bin, idx, w_ev)
            mid = 0.5 * (bins[:-1] + bins[1:])
            keep = w_bin > 0
            t_ev, w_ev = mid[keep], w_bin[keep] / w_bin[keep].sum()
        self.t_eval_ = t_ev
        self.w_eval_ = w_ev
        tau = float(np.quantile(t, 0.95))
        self.t_rmst_ = np.linspace(1.0, max(tau, 10.0), 120)
        self.y_med_grid_ = np.linspace(np.log(1.0), np.log(max(t.max() * 4.0, 5000.0)), 240)

    def predict_components(self, X):
        X = np.asarray(X, float)
        mu = self.alpha_ + X @ self.beta_
        sfn = lambda yg: _component_survival(self.family, yg, mu, self.u_)
        out = _score_from_curve(sfn, self.t_eval_, self.w_eval_, self.t_rmst_, self.y_med_grid_)
        out["linear"] = -mu
        return out

    def predict(self, X, mode="cdf"):
        return self.predict_components(X)[mode]


class GammaFrailtyWeibull:
    """Continuous latent multiplicative frailty Weibull AFT (closed-form Burr XII).

    Assumes h(t | x, W) = W * h_0(t | x) with W ~ Gamma(1/theta, 1/theta),
    producing non-proportional declining tail hazard without discrete mixtures:
        S(t | x) = (1 + theta * H_0(t | x))^(-1 / theta)
    """

    def __init__(self, l2=0.05, l2_theta=0.02):
        self.l2 = float(l2)
        self.l2_theta = float(l2_theta)

    def fit(self, X, t, e):
        X = np.asarray(X, float)
        t = np.asarray(t, float)
        e = np.asarray(e, float)
        n, p = X.shape
        y = np.log(np.maximum(t, 1e-3))

        hom = SingleAFT("weibull", l2=self.l2).fit(X, t, e)
        theta0 = np.concatenate(([hom.alpha_, hom.u_, np.log(0.25)], hom.beta_))

        def obj(params):
            alpha, u, log_th = params[0], params[1], params[2]
            beta = params[3:]
            sigma = np.exp(u)
            inv_s = 1.0 / sigma
            th = np.exp(log_th)
            z = np.clip((y - (alpha + X @ beta)) * inv_s, -30.0, 30.0)
            a = np.exp(z)
            # q = 1 + th * a; log(q) stable via log1p
            log_q = np.log1p(th * a)
            q = 1.0 + th * a
            inv_q = 1.0 / q
            # log L = e*(z - u) - (e + 1/th)*log(1 + th*a)
            ll = e * (z - u) - (e + 1.0 / th) * log_q
            nll = -np.mean(ll)
            pen = (0.5 * self.l2 * float(beta @ beta)
                   + 0.005 * (u - hom.u_) ** 2
                   + 0.5 * self.l2_theta * (log_th - np.log(0.3)) ** 2)

            # d_ll / d_z = e - (e + 1/th) * (th * a / q) = e - (1 + e*th)*a/q
            dz = e - (1.0 + e * th) * a * inv_q
            d_mu = -dz * inv_s
            d_u = -e - z * dz
            # d_ll / d_th = (1/th^2)*log_q - (e + 1/th)*a/q
            d_th = log_q / (th * th) - (e + 1.0 / th) * a * inv_q
            d_log_th = d_th * th

            g_alpha = -np.mean(d_mu)
            g_u = -np.mean(d_u) + 0.01 * (u - hom.u_)
            g_log_th = -np.mean(d_log_th) + self.l2_theta * (log_th - np.log(0.3))
            g_beta = -(X.T @ d_mu) / n + self.l2 * beta
            return float(nll + pen), np.concatenate(([g_alpha, g_u, g_log_th], g_beta))

        bounds = [(None, None), (-2.5, 2.5), (-6.0, 2.0)] + [(None, None)] * p
        with threadpool_limits(limits=1, user_api="blas"):
            res = minimize(obj, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 600, "ftol": 1e-11})
        self.alpha_ = float(res.x[0])
        self.u_ = float(res.x[1])
        self.theta_ = float(np.exp(res.x[2]))
        self.beta_ = res.x[3:].copy()
        self.converged_ = bool(res.success)
        self.t_eval_, self.w_eval_ = hom.t_eval_, hom.w_eval_
        self.t_rmst_, self.y_med_grid_ = hom.t_rmst_, hom.y_med_grid_
        return self

    def survival(self, X, y_grid):
        X = np.asarray(X, float)
        mu = self.alpha_ + X @ self.beta_
        z = np.clip((y_grid[None, :] - mu[:, None]) / np.exp(self.u_), -30.0, 30.0)
        a = np.exp(z)
        return np.exp(-np.log1p(self.theta_ * a) / self.theta_)

    def predict_components(self, X):
        out = _score_from_curve(lambda yg: self.survival(X, yg),
                                self.t_eval_, self.w_eval_, self.t_rmst_, self.y_med_grid_)
        out["linear"] = -(self.alpha_ + np.asarray(X, float) @ self.beta_)
        return out

    def predict(self, X, mode="cdf"):
        return self.predict_components(X)[mode]


class LatentMixtureAFT:
    """Two-component latent-subgroup mixture survival AFT model.

    Generative model:
        Z_i ~ Bernoulli(pi(g_i)),  pi(g_i) = sigmoid(gamma_0 + g_i^T gamma)
        log(T_i - 99) | (Z_i = 1, x_i) ~ Dist(alpha_1 + x_i^T (beta + delta), sigma_1)  [fast]
        log(T_i - 99) | (Z_i = 0, x_i) ~ Dist(alpha_0 + x_i^T (beta - delta), sigma_0)  [durable]

    Identifiability enforced strictly by alpha_0 = alpha_1 + exp(log_gap), gap >= 0.15.
    Fitted deterministically via multi-start damped EM + L-BFGS-B joint MLE polish.
    """

    def __init__(
        self,
        family="weibull",
        l2_beta=0.06,
        l2_delta=0.60,
        l2_gamma=0.12,
        l2_u=0.08,
        l2_gap=0.02,
        delta_mode="shrink",
        use_gate_cov=True,
        em_iters=35,
        init_quantiles=(0.25, 0.45, 0.65),
    ):
        self.family = family
        self.l2_beta = float(l2_beta)
        self.l2_delta = float(l2_delta)
        self.l2_gamma = float(l2_gamma)
        self.l2_u = float(l2_u)
        self.l2_gap = float(l2_gap)
        self.delta_mode = delta_mode
        self.use_gate_cov = bool(use_gate_cov)
        self.em_iters = int(em_iters)
        self.init_quantiles = tuple(init_quantiles)

    def _pack(self, a1, log_gap, u1, u0, g0, gamma, beta, delta):
        parts = [np.array([a1, log_gap, u1, u0, g0]), beta]
        if self.delta_mode != "shared":
            parts.append(delta)
        if self.use_gate_cov:
            parts.append(gamma)
        return np.concatenate(parts)

    def _unpack(self, params, px, pg):
        a1, log_gap, u1, u0, g0 = params[:5]
        pos = 5
        beta = params[pos:pos + px]
        pos += px
        if self.delta_mode != "shared":
            delta = params[pos:pos + px]
            pos += px
        else:
            delta = np.zeros(px)
        if self.use_gate_cov:
            gamma = params[pos:pos + pg]
        else:
            gamma = np.zeros(pg)
        return a1, log_gap, u1, u0, g0, gamma, beta, delta

    def _neg_penalized_ll(self, params, X, G, y, e, u_prior):
        n, px = X.shape
        pg = G.shape[1]
        a1, log_gap, u1, u0, g0, gamma, beta, delta = self._unpack(params, px, pg)
        gap = np.exp(log_gap)
        a0 = a1 + gap

        mu1 = a1 + X @ (beta + delta)
        mu0 = a0 + X @ (beta - delta)
        ll1, _, d_mu1, d_u1 = _component_ll_and_grads(self.family, y, e, mu1, u1)
        ll0, _, d_mu0, d_u0 = _component_ll_and_grads(self.family, y, e, mu0, u0)

        eta = g0 + (G @ gamma if self.use_gate_cov else 0.0)
        pi = expit(eta)
        log_pi1 = -_softplus(-eta)
        log_pi0 = -_softplus(eta)
        c1 = log_pi1 + ll1
        c0 = log_pi0 + ll0
        ll_mix = np.logaddexp(c1, c0)
        r1 = expit(np.clip(c1 - c0, -50.0, 50.0))
        r0 = 1.0 - r1

        nll = -np.mean(ll_mix)
        # Regularization keeps components well-posed on small n (~917)
        pen = (
            0.5 * self.l2_beta * float(beta @ beta)
            + (0.5 * self.l2_delta * float(delta @ delta) if self.delta_mode != "shared" else 0.0)
            + (0.5 * self.l2_gamma * float(gamma @ gamma) if self.use_gate_cov else 0.0)
            + 0.5 * self.l2_u * ((u1 - u_prior) ** 2 + (u0 - u_prior) ** 2)
            + 0.5 * self.l2_gap * ((log_gap - np.log(1.1)) ** 2)
            + 0.005 * (g0 ** 2)
        )

        # Envelope theorem gradients
        w1 = r1 * d_mu1
        w0 = r0 * d_mu0
        d_eta = r1 - pi
        g_a1 = -np.mean(w1 + w0)
        g_log_gap = -np.mean(w0) * gap + self.l2_gap * (log_gap - np.log(1.1))
        g_u1 = -np.mean(r1 * d_u1) + self.l2_u * (u1 - u_prior)
        g_u0 = -np.mean(r0 * d_u0) + self.l2_u * (u0 - u_prior)
        g_g0 = -np.mean(d_eta) + 0.01 * g0
        g_beta = -(X.T @ (w1 + w0)) / n + self.l2_beta * beta
        g_delta = -(X.T @ (w1 - w0)) / n + self.l2_delta * delta
        g_gamma = -(G.T @ d_eta) / n + self.l2_gamma * gamma

        grad = self._pack(g_a1, g_log_gap, g_u1, g_u0, g_g0, g_gamma, g_beta, g_delta)
        return float(nll + pen), grad

    def _fit_em_start(self, X, G, t, e, y, hom, q_split):
        """One deterministic damped EM run initialized from homogeneous residuals."""
        n, px = X.shape
        pg = G.shape[1]
        resid = y - (hom.alpha_ + X @ hom.beta_)
        cut = float(np.quantile(resid, q_split))
        r1 = expit(-(resid - cut) / max(np.std(resid) * 0.6, 0.2))
        r1 = np.clip(r1, 0.05, 0.95)
        pi_bar = float(np.mean(r1))

        g0 = float(np.log(pi_bar / (1.0 - pi_bar)))
        gamma = np.zeros(pg)
        a1 = hom.alpha_ - 0.55
        a0 = hom.alpha_ + 0.55
        u1 = float(np.clip(hom.u_ - 0.15, -2.0, 2.0))
        u0 = float(np.clip(hom.u_ - 0.10, -2.0, 2.0))
        beta = hom.beta_.copy()
        delta = np.zeros(px)

        def _fit_gate(r_target, g0_cur, gm_cur):
            if not self.use_gate_cov:
                pbar = float(np.clip(np.mean(r_target), 0.02, 0.98))
                return float(np.log(pbar / (1.0 - pbar))), np.zeros(pg)
            x0 = np.concatenate(([g0_cur], gm_cur))

            def g_obj(v):
                eta = v[0] + G @ v[1:]
                loss = np.mean(_softplus(eta) - r_target * eta) + 0.5 * self.l2_gamma * float(v[1:] @ v[1:]) + 0.005 * v[0] ** 2
                diff = (expit(eta) - r_target) / n
                return float(loss), np.concatenate(([diff.sum() + 0.01 * v[0]], G.T @ diff + self.l2_gamma * v[1:]))

            res = minimize(g_obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 80})
            return float(res.x[0]), res.x[1:].copy()

        def _m_components(r1_cur, a1_c, a0_c, u1_c, u0_c, beta_c, delta_c):
            r0_cur = 1.0 - r1_cur
            gap_c = float(np.log(np.clip(a0_c - a1_c, 0.15, 6.0)))
            parts = [np.array([a1_c, gap_c, u1_c, u0_c]), beta_c]
            if self.delta_mode != "shared":
                parts.append(delta_c)
            x0 = np.concatenate(parts)

            def c_obj(v):
                _a1, _lg, _u1, _u0 = v[:4]
                _gap = np.exp(_lg)
                _b = v[4:4 + px]
                _d = v[4 + px:] if self.delta_mode != "shared" else np.zeros(px)
                ll1, _, dm1, du1 = _component_ll_and_grads(self.family, y, e, _a1 + X @ (_b + _d), _u1)
                ll0, _, dm0, du0 = _component_ll_and_grads(self.family, y, e, _a1 + _gap + X @ (_b - _d), _u0)
                nll = -np.mean(r1_cur * ll1 + r0_cur * ll0)
                pen = (0.5 * self.l2_beta * float(_b @ _b)
                       + (0.5 * self.l2_delta * float(_d @ _d) if self.delta_mode != "shared" else 0.0)
                       + 0.5 * self.l2_u * ((_u1 - hom.u_) ** 2 + (_u0 - hom.u_) ** 2)
                       + 0.5 * self.l2_gap * ((_lg - np.log(1.1)) ** 2))
                w1, w0 = r1_cur * dm1, r0_cur * dm0
                ga1 = -np.mean(w1 + w0)
                glg = -np.mean(w0) * _gap + self.l2_gap * (_lg - np.log(1.1))
                gu1 = -np.mean(r1_cur * du1) + self.l2_u * (_u1 - hom.u_)
                gu0 = -np.mean(r0_cur * du0) + self.l2_u * (_u0 - hom.u_)
                gb = -(X.T @ (w1 + w0)) / n + self.l2_beta * _b
                gp = [np.array([ga1, glg, gu1, gu0]), gb]
                if self.delta_mode != "shared":
                    gp.append(-(X.T @ (w1 - w0)) / n + self.l2_delta * _d)
                return float(nll + pen), np.concatenate(gp)

            bnds = [(None, None), (np.log(0.15), np.log(5.0)), (-2.2, 2.2), (-2.2, 2.2)]
            bnds.extend([(None, None)] * (px if self.delta_mode == "shared" else 2 * px))
            res = minimize(c_obj, x0, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 60})
            _a1, _lg, _u1, _u0 = res.x[:4]
            _b = res.x[4:4 + px]
            _d = res.x[4 + px:] if self.delta_mode != "shared" else np.zeros(px)
            return float(_a1), float(_a1 + np.exp(_lg)), float(_u1), float(_u0), _b.copy(), _d.copy()

        prev = np.inf
        for it in range(self.em_iters):
            # M-step
            g0, gamma = _fit_gate(r1, g0, gamma)
            a1, a0, u1, u0, beta, delta = _m_components(r1, a1, a0, u1, u0, beta, delta)
            # E-step
            ll1, _, _, _ = _component_ll_and_grads(self.family, y, e, a1 + X @ (beta + delta), u1)
            ll0, _, _, _ = _component_ll_and_grads(self.family, y, e, a0 + X @ (beta - delta), u0)
            eta = g0 + (G @ gamma if self.use_gate_cov else 0.0)
            c1 = -_softplus(-eta) + ll1
            c0 = -_softplus(eta) + ll0
            r_new = expit(np.clip(c1 - c0, -50.0, 50.0))
            r1 = 0.7 * r_new + 0.3 * r1
            p_cur = self._pack(a1, np.log(max(a0 - a1, 0.15)), u1, u0, g0, gamma, beta, delta)
            val, _ = self._neg_penalized_ll(p_cur, X, G, y, e, hom.u_)
            if abs(prev - val) < 1e-6:
                break
            prev = val

        return self._pack(a1, np.log(max(a0 - a1, 0.15)), u1, u0, g0, gamma, beta, delta)

    def fit(self, X, G, t, e):
        X = np.asarray(X, float)
        G = np.asarray(G, float)
        t = np.asarray(t, float)
        e = np.asarray(e, float)
        n, px = X.shape
        pg = G.shape[1]
        y = np.log(np.maximum(t, 1e-3))

        hom = SingleAFT(self.family, l2=self.l2_beta).fit(X, t, e)
        self.hom_nll_ = hom.nll_
        self.u_prior_ = hom.u_
        self.t_eval_, self.w_eval_ = hom.t_eval_, hom.w_eval_
        self.t_rmst_, self.y_med_grid_ = hom.t_rmst_, hom.y_med_grid_

        n_extra = (px if self.delta_mode != "shared" else 0) + (pg if self.use_gate_cov else 0)
        bounds = (
            [(None, None), (np.log(0.15), np.log(5.0)), (-2.2, 2.2), (-2.2, 2.2), (-4.0, 4.0)]
            + [(None, None)] * (px + n_extra)
        )

        best_val = np.inf
        best_res = None
        with threadpool_limits(limits=1, user_api="blas"):
            for q in self.init_quantiles:
                init_p = self._fit_em_start(X, G, t, e, y, hom, q)
                res = minimize(
                    self._neg_penalized_ll,
                    init_p,
                    args=(X, G, y, e, hom.u_),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 500, "ftol": 1e-11},
                )
                if res.fun < best_val:
                    best_val = float(res.fun)
                    best_res = res

        a1, log_gap, u1, u0, g0, gamma, beta, delta = self._unpack(best_res.x, px, pg)
        self.a1_ = float(a1)
        self.gap_ = float(np.exp(log_gap))
        self.a0_ = float(a1 + self.gap_)
        self.u1_ = float(u1)
        self.u0_ = float(u0)
        self.g0_ = float(g0)
        self.gamma_ = gamma.copy()
        self.beta_ = beta.copy()
        self.delta_ = delta.copy()
        self.nll_ = float(best_res.fun)
        self.converged_ = bool(best_res.success)
        # Diagnostics on fit fold
        pi_tr = expit(self.g0_ + (G @ self.gamma_ if self.use_gate_cov else 0.0))
        self.mean_pi_fast_ = float(np.mean(pi_tr))
        self.raw_ll_gain_ = float(self._raw_mean_ll(X, G, y, e) - self._hom_raw_mean_ll(hom, X, y, e))
        return self

    def _raw_mean_ll(self, X, G, y, e):
        mu1 = self.a1_ + X @ (self.beta_ + self.delta_)
        mu0 = self.a0_ + X @ (self.beta_ - self.delta_)
        ll1, _, _, _ = _component_ll_and_grads(self.family, y, e, mu1, self.u1_)
        ll0, _, _, _ = _component_ll_and_grads(self.family, y, e, mu0, self.u0_)
        eta = self.g0_ + (G @ self.gamma_ if self.use_gate_cov else 0.0)
        return float(np.mean(np.logaddexp(-_softplus(-eta) + ll1, -_softplus(eta) + ll0)))

    @staticmethod
    def _hom_raw_mean_ll(hom, X, y, e):
        ll, _, _, _ = _component_ll_and_grads(hom.family, y, e, hom.alpha_ + X @ hom.beta_, hom.u_)
        return float(np.mean(ll))

    def gate_prob(self, G):
        G = np.asarray(G, float)
        if not self.use_gate_cov:
            return np.full(G.shape[0], float(expit(self.g0_)), dtype=float)
        return expit(self.g0_ + G @ self.gamma_)

    def survival(self, X, G, y_grid):
        X = np.asarray(X, float)
        G = np.asarray(G, float)
        pi = self.gate_prob(G)[:, None]
        mu1 = self.a1_ + X @ (self.beta_ + self.delta_)
        mu0 = self.a0_ + X @ (self.beta_ - self.delta_)
        s1 = _component_survival(self.family, y_grid, mu1, self.u1_)
        s0 = _component_survival(self.family, y_grid, mu0, self.u0_)
        return pi * s1 + (1.0 - pi) * s0

    def predict_components(self, X, G):
        out = _score_from_curve(lambda yg: self.survival(X, G, yg),
                                self.t_eval_, self.w_eval_, self.t_rmst_, self.y_med_grid_)
        out["gate"] = self.gate_prob(G)
        return out

    def predict(self, X, G, mode="cdf"):
        return self.predict_components(X, G)[mode]


def _newton_tree_step(Xtr, Xte, grad, hess, rng, *, max_depth, min_leaf,
                      subsample, colsample, l2_leaf, max_step=1.5):
    """Fit one randomized shallow tree using exact 2nd-order Newton leaf weights."""
    from sklearn.tree import DecisionTreeRegressor

    n, p = Xtr.shape
    row = rng.choice(n, max(10, int(n * subsample)), replace=False)
    col = rng.choice(p, max(1, int(p * colsample)), replace=False)
    g_sub = grad[row]
    h_sub = np.maximum(hess[row], 1e-6)
    # Fit splits to Newton pseudo-response (weighted by curvature h_sub)
    pseudo = np.clip(g_sub / (h_sub + 0.05), -4.0, 4.0)
    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        splitter="best",
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    tree.fit(Xtr[np.ix_(row, col)], pseudo, sample_weight=h_sub)

    # Exact regularized Newton leaf value using subsample sums
    leaves_sub = tree.apply(Xtr[np.ix_(row, col)])
    max_id = int(leaves_sub.max()) + 1
    g_leaf = np.bincount(leaves_sub, weights=g_sub, minlength=max_id)
    h_leaf = np.bincount(leaves_sub, weights=h_sub, minlength=max_id)
    w_leaf = np.clip(g_leaf / (h_leaf + l2_leaf), -max_step, max_step)

    upd_tr = w_leaf[tree.apply(Xtr[:, col])]
    upd_te = w_leaf[tree.apply(Xte[:, col])]
    return upd_tr, upd_te


class NewtonBoostedMixture:
    """Exact 2nd-order Newton functional-gradient boosting of a right-censored
    2-component latent-subgroup mixture survival likelihood (Weibull / Log-Normal
    / Log-Logistic).

    When ``is_mixture=False``, fits the matched homogeneous K=1 control under the
    exact same tree/Newton/regularization schedule.
    """

    def __init__(
        self,
        family="weibull",
        is_mixture=True,
        n_rounds=120,
        lr=0.04,
        max_depth=2,
        min_leaf=22,
        subsample=0.75,
        colsample=0.55,
        l2_leaf=18.0,
        l2_gate_leaf=10.0,
        delta_scale=0.25,
        gate_scale=0.75,
        seed=0,
    ):
        self.family = family
        self.is_mixture = bool(is_mixture)
        self.n_rounds = int(n_rounds)
        self.lr = float(lr)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.subsample = float(subsample)
        self.colsample = float(colsample)
        self.l2_leaf = float(l2_leaf)
        self.l2_gate_leaf = float(l2_gate_leaf)
        self.delta_scale = float(delta_scale)
        self.gate_scale = float(gate_scale)
        self.seed = int(seed)

    def fit_predict_components(self, X_tr, t_tr, e_tr, X_te):
        """Fit strictly on (X_tr, t_tr, e_tr) and return survival-curve risk dict on X_te."""
        X_tr = np.asarray(X_tr, float)
        X_te = np.asarray(X_te, float)
        t_tr = np.asarray(t_tr, float)
        e_tr = np.asarray(e_tr, float)
        n = X_tr.shape[0]
        y = np.log(np.maximum(t_tr, 1e-3))
        rng = np.random.default_rng(self.seed)

        # Intercept + scale homogeneous baseline (no covariates)
        hom = SingleAFT(self.family, l2=1e9).fit(np.zeros((n, 1)), t_tr, e_tr)
        u_prior = hom.u_

        if not self.is_mixture:
            mu_tr = np.full(n, hom.alpha_, dtype=float)
            mu_te = np.full(len(X_te), hom.alpha_, dtype=float)
            u = u_prior
            for m in range(self.n_rounds):
                _, _, dm, du, hm = _component_ll_and_grads(self.family, y, e_tr, mu_tr, u, return_hess=True)
                upd_tr, upd_te = _newton_tree_step(
                    X_tr, X_te, dm, hm, rng,
                    max_depth=self.max_depth, min_leaf=self.min_leaf,
                    subsample=self.subsample, colsample=self.colsample,
                    l2_leaf=self.l2_leaf,
                )
                mu_tr += self.lr * upd_tr
                mu_te += self.lr * upd_te
                if (m + 1) % 15 == 0:
                    u = float(np.clip(u + 0.04 * np.mean(du), u_prior - 0.5, u_prior + 0.5))
            sfn = lambda yg: _component_survival(self.family, yg, mu_te, u)
            out = _score_from_curve(sfn, hom.t_eval_, hom.w_eval_, hom.t_rmst_, hom.y_med_grid_)
            self.raw_ll_gain_ = 0.0
            self.gap_ = 0.0
            self.mean_pi_fast_ = 1.0
            return out

        # 2-component latent-subgroup mixture initialized symmetrically around hom.alpha_
        a1, a0 = hom.alpha_ - 0.45, hom.alpha_ + 0.45
        u1 = float(np.clip(u_prior - 0.12, -2.0, 2.0))
        u0 = float(np.clip(u_prior - 0.05, -2.0, 2.0))
        mu_sh_tr = np.zeros(n, dtype=float)
        mu_sh_te = np.zeros(len(X_te), dtype=float)
        d_tr = np.zeros(n, dtype=float)
        d_te = np.zeros(len(X_te), dtype=float)
        eta_tr = np.zeros(n, dtype=float)
        eta_te = np.zeros(len(X_te), dtype=float)

        for m in range(self.n_rounds):
            ll1, _, dm1, du1, hm1 = _component_ll_and_grads(
                self.family, y, e_tr, a1 + mu_sh_tr + d_tr, u1, return_hess=True
            )
            ll0, _, dm0, du0, hm0 = _component_ll_and_grads(
                self.family, y, e_tr, a0 + mu_sh_tr - d_tr, u0, return_hess=True
            )
            c1 = -_softplus(-eta_tr) + ll1
            c0 = -_softplus(eta_tr) + ll0
            r1 = expit(np.clip(c1 - c0, -50.0, 50.0))
            r0 = 1.0 - r1
            pi = expit(eta_tr)

            # 1. Shared component location update (exact EM complete-data Newton step)
            g_sh = r1 * dm1 + r0 * dm0
            h_sh = r1 * hm1 + r0 * hm0
            utr, ute = _newton_tree_step(
                X_tr, X_te, g_sh, h_sh, rng,
                max_depth=self.max_depth, min_leaf=self.min_leaf,
                subsample=self.subsample, colsample=self.colsample,
                l2_leaf=self.l2_leaf,
            )
            mu_sh_tr += self.lr * utr
            mu_sh_te += self.lr * ute

            # 2. Latent subgroup gating update (exact Newton logistic step on E-step responsibilities)
            g_eta = r1 - pi
            h_eta = np.maximum(pi * (1.0 - pi), 1e-4)
            gtr, gte = _newton_tree_step(
                X_tr, X_te, g_eta, h_eta, rng,
                max_depth=self.max_depth, min_leaf=self.min_leaf,
                subsample=self.subsample, colsample=self.colsample,
                l2_leaf=self.l2_gate_leaf,
            )
            eta_tr += (self.lr * self.gate_scale) * gtr
            eta_te += (self.lr * self.gate_scale) * gte

            # 3. Heavily shrunk subgroup-specific contrast delta(x) (depth-1 stumps only)
            if self.delta_scale > 0.0:
                g_d = r1 * dm1 - r0 * dm0
                dtr, dte = _newton_tree_step(
                    X_tr, X_te, g_d, h_sh, rng,
                    max_depth=1, min_leaf=self.min_leaf * 2,
                    subsample=self.subsample, colsample=self.colsample,
                    l2_leaf=self.l2_leaf * 2.5,
                )
                d_tr += (self.lr * self.delta_scale) * dtr
                d_te += (self.lr * self.delta_scale) * dte

            if (m + 1) % 15 == 0:
                a1 += 0.06 * float(np.mean(r1 * dm1) / max(np.mean(r1 * hm1), 0.1))
                a0 += 0.06 * float(np.mean(r0 * dm0) / max(np.mean(r0 * hm0), 0.1))
                if a0 - a1 < 0.25:
                    mid = 0.5 * (a0 + a1)
                    a1, a0 = mid - 0.125, mid + 0.125
                u1 = float(np.clip(u1 + 0.04 * np.mean(r1 * du1), u_prior - 0.5, u_prior + 0.4))
                u0 = float(np.clip(u0 + 0.04 * np.mean(r0 * du0), u_prior - 0.5, u_prior + 0.4))

        self.gap_ = float(a0 - a1)
        self.mean_pi_fast_ = float(np.mean(expit(eta_tr)))
        # Compute training marginal LL gain vs covariate-free homogeneous baseline
        ll1_f, _, _, _ = _component_ll_and_grads(self.family, y, e_tr, a1 + mu_sh_tr + d_tr, u1)
        ll0_f, _, _, _ = _component_ll_and_grads(self.family, y, e_tr, a0 + mu_sh_tr - d_tr, u0)
        ll_m = np.mean(np.logaddexp(-_softplus(-eta_tr) + ll1_f, -_softplus(eta_tr) + ll0_f))
        self.raw_ll_gain_ = float(ll_m + hom.nll_)

        pi_te = expit(eta_te)[:, None]
        sfn = lambda yg: (
            pi_te * _component_survival(self.family, yg, a1 + mu_sh_te + d_te, u1)
            + (1.0 - pi_te) * _component_survival(self.family, yg, a0 + mu_sh_te - d_te, u0)
        )
        out = _score_from_curve(sfn, hom.t_eval_, hom.w_eval_, hom.t_rmst_, hom.y_med_grid_)
        out["gate"] = expit(eta_te)
        return out

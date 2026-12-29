"""Censored location-scale regression with one or two latent components."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr

FAMILIES = ("weibull", "lognormal", "loglogistic")
SCALE_BOUND = 0.55


def event_grid(t, e):
    """Times and normalized probability masses of fit-only Kaplan-Meier jumps."""
    times, ix, counts = np.unique(t, return_inverse=True, return_counts=True)
    deaths = np.bincount(ix, weights=e)
    at_risk = np.cumsum(counts[::-1])[::-1]
    hazard = deaths / at_risk
    jumps = hazard * np.r_[1., np.cumprod(1. - hazard)[:-1]]
    if not jumps.sum():
        raise ValueError("Need at least one observed event")
    return times[jumps > 0], jumps[jumps > 0] / jumps.sum()


def component(family, y, e, mu, u):
    """Log-time likelihood, location and log-scale scores, log survival."""
    inv = np.exp(-u)
    z = (y - mu) * inv
    if family == "weibull":
        log_s = -np.exp(z)
        ll = log_s + e * (z - u)
        dz = log_s + e
    elif family == "lognormal":
        log_s = log_ndtr(-z)
        log_pdf = -0.5 * (z*z + np.log(2*np.pi))
        ll = e * (log_pdf - u) + (1-e) * log_s
        dz = -e*z - (1-e)*np.exp(log_pdf - log_s)
    elif family == "loglogistic":
        log_s = -np.logaddexp(0., z)
        ll = (1+e)*log_s + e*(z-u)
        dz = e - (1+e)*expit(z)
    else:
        raise ValueError(f"Unknown family {family}")
    return ll, -inv*dz, -e-z*dz, log_s


class ScaleAFT:
    """Ridge AFT with a bounded shared log-scale shift and optional mixture.

    Both components share the location slope, with a penalized contrast.
    Intercepts are ordered at the mean feature vector. The gate uses G.
    """
    def __init__(self, family, ridge, scale_ridge, mixture):
        self.family = family
        self.ridge = ridge
        self.scale_ridge = scale_ridge
        self.mixture = mixture

    def _parts(self, theta, X, G):
        p = X.shape[1]
        a, u = theta[:2]
        loc = a + X @ theta[2:2+p]
        end = 2+p
        shift = np.zeros(len(X))
        if self.scale_ridge is not None:
            shift = np.tanh(X @ theta[end:end+p])
            end += p
        scale = u + SCALE_BOUND*shift
        if not self.mixture:
            return [(loc, scale)], None, shift
        gap, du, gate = theta[end:end+3]
        contrast = np.exp(gap)/2 + X @ theta[end+3:end+3+p]
        eta = gate + G @ theta[end+3+p:]
        return [(loc-contrast, scale-du), (loc+contrast, scale+du)], eta, shift

    def _likelihood(self, theta, X, G, y, e):
        parts, eta, shift = self._parts(theta, X, G)
        l1, m1, s1, _ = component(self.family, y, e, *parts[0])
        if not self.mixture:
            return l1, m1, s1, shift, None
        l0, m0, s0, _ = component(self.family, y, e, *parts[1])
        c1 = l1 - np.logaddexp(0, -eta)
        c0 = l0 - np.logaddexp(0, eta)
        r = expit(c1-c0)
        dm = r*m1 + (1-r)*m0
        ds = r*s1 + (1-r)*s0
        extra = ((1-r)*m0-r*m1, (1-r)*s0-r*s1, r-expit(eta))
        return np.logaddexp(c1, c0), dm, ds, shift, extra

    def objective(self, theta, X, G, y, e):
        ll, dm, ds, shift, extra = self._likelihood(theta, X, G, y, e)
        n, p = X.shape
        score = [dm.sum(), ds.sum(), *(X.T @ dm)]
        weights = [0., .01] + [self.ridge]*p
        if self.scale_ridge is not None:
            score.extend(X.T @ (ds*SCALE_BOUND*(1-shift**2)))
            weights.extend([self.scale_ridge]*p)
        if extra is not None:
            dc, du, dg = extra
            half_gap = np.exp(theta[len(score)])/2
            score.extend([half_gap*dc.sum(), du.sum(), dg.sum()])
            score.extend(X.T @ dc)
            score.extend(G.T @ dg)
            weights.extend([.03, .20, .01] + [.50]*p + [.30]*G.shape[1])
        penalty = theta * weights
        return -ll.mean() + .5*(theta @ penalty), penalty - np.asarray(score)/n

    def fit(self, X, G, t, e, initial=None):
        if not np.all(t > 0) or not np.any(e):
            raise ValueError("Need positive times and observed events")
        y = np.log(t)
        p = X.shape[1]
        width = p * (1 + int(self.scale_ridge is not None))
        start = np.r_[np.mean(y), 0., np.zeros(width)]
        bounds = [(None, None), (-1.7, 1.7)] + [(None, None)] * width
        if initial is not None:
            start[:] = initial.theta_
        starts = [start]
        if self.mixture:
            bounds.extend([(-1.9, 1.5), (-.65, .65), (-4, 4)])
            bounds.extend([(None, None)]*(p+G.shape[1]))
            starts = [np.r_[start, 0., sign*.12, sign*.55, np.zeros(p+G.shape[1])]
                      for sign in (-1, 1)]
        fits = [minimize(self.objective, s, args=(X, G, y, e), jac=True,
                         method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 350, "ftol": 1e-10, "gtol": 1e-6})
                for s in starts]
        valid = [f for f in fits if f.success and np.isfinite(f.fun)]
        if not valid:
            raise RuntimeError(f"AFT optimization failed: {[f.message for f in fits]}")
        self.theta_ = min(valid, key=lambda f: f.fun).x
        return self

    def log_likelihood(self, X, G, t, e):
        return self._likelihood(self.theta_, X, G, np.log(t), e)[0] - e*np.log(t)

    def survival(self, X, G, times):
        parts, eta, _ = self._parts(self.theta_, X, G)
        def curve(mu, u):
            return np.exp(component(self.family, np.log(times)[None, :], 0.,
                                    mu[:, None], u[:, None])[3])
        if eta is None:
            return curve(*parts[0])
        pi = expit(eta)[:, None]
        return pi*curve(*parts[0]) + (1-pi)*curve(*parts[1])

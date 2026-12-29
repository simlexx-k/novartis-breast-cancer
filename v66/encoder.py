"""Small masked-block denoising encoder. No survival labels are accepted."""
import numpy as np
import pandas as pd

from .panel import BLOCKS

WIDTH = 32
STEPS = 240


def fit_stats(frame, min_observed=20, min_minor=8):
    n = frame.count()
    minor = n - frame.eq(frame.mode().iloc[0]).sum()
    active = frame.columns[(n>=min_observed) & (minor>=min_minor)]
    x = frame.loc[:,active]
    lo, hi = x.quantile(.01), x.quantile(.99)
    x = x.clip(lo,hi,axis=1)
    mu, sd = x.mean(), x.std(ddof=0)
    return pd.DataFrame({"lo":lo,"hi":hi,"mu":mu,"sd":sd}).loc[sd>1e-7]


def apply_stats(frame, stats):
    x = frame.reindex(columns=stats.index).to_numpy(dtype=float)
    clipped = np.clip(x, stats.lo.to_numpy(), stats.hi.to_numpy())
    z = np.clip((clipped-stats.mu.to_numpy())/stats.sd.to_numpy(),-3.,3.)
    return np.nan_to_num(z), np.isfinite(x)


def masked_batch(x, observed, group, task, width):
    """One hidden view per row, or all views visible for auxiliary prediction."""
    hidden = task[:,None] == group
    inputs = x[:,:width]*(~hidden[:,:width])
    weights = (observed & hidden).astype(float)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1)
    return inputs, weights


def objective(params, inputs, y, weights):
    w, b, head, offset = params
    h = np.tanh(inputs @ w+b)
    error = h @ head+offset-y
    grad = weights*error/len(y)
    back = (grad @ head.T)*(1-h*h)
    return .5*np.sum(error*grad), (inputs.T @ back, back.sum(0), h.T @ grad, grad.sum(0))


class MaskedEncoder:
    def fit(self, frame, aux, *, steps=STEPS, seed=6601):
        if not frame.index.is_unique or not frame.index.equals(aux.index):
            raise ValueError("Misaligned encoder inputs")
        self.stats = fit_stats(frame)
        self.aux_stats = fit_stats(aux, min_minor=max(18,len(aux)//25))
        x, seen = apply_stats(frame,self.stats)
        y, aux_seen = apply_stats(aux,self.aux_stats)
        n, p = x.shape
        if not p:
            raise ValueError("No supported inputs")
        blocks = [BLOCKS.index(c.split("__")[0]) for c in self.stats.index]
        self.group = np.array(blocks+[len(BLOCKS)]*y.shape[1])
        targets = np.column_stack([x,y])
        observed = np.column_stack([seen,aux_seen])
        rng = np.random.default_rng(seed)
        params = [rng.normal(0,.50/np.sqrt(p),(p,WIDTH)), np.zeros(WIDTH),
                  rng.normal(0,.05,(WIDTH,targets.shape[1])), np.zeros(targets.shape[1])]
        self.before = params[0].copy()
        m, v = [np.zeros_like(a) for a in params], [np.zeros_like(a) for a in params]
        tasks = np.unique(self.group)
        for step in range(1,steps+1):
            rows = rng.integers(n, size=192)
            task = rng.choice(tasks,size=len(rows))
            inp, weight = masked_batch(targets[rows],observed[rows],self.group,task,p)
            _, grad = objective(params,inp,targets[rows],weight)
            for j, (a,g) in enumerate(zip(params,grad)):
                m[j] = .9*m[j]+.1*g
                v[j] = .999*v[j]+.001*g*g
                rate = .006*np.sqrt(1-.999**step)/(1-.9**step)
                a -= rate*m[j]/(np.sqrt(v[j])+1e-8)
                if j in (0,2):
                    a *= .9996
        self.w, self.bias, self.head, self.offset = params
        return self

    def encode(self, frame, trained=True):
        x, _ = apply_stats(frame,self.stats)
        if trained:
            return np.tanh(x @ self.w+self.bias)
        return np.tanh(x @ self.before)

    def reconstruction(self, frame):
        """Held-out squared error reduction relative to the training mean."""
        x, seen = apply_stats(frame, self.stats)
        result = {}
        for k, name in enumerate(BLOCKS):
            subset = self.group[:x.shape[1]] == k
            masked = x.copy()
            masked[:,subset] = 0.
            h = np.tanh(masked @ self.w + self.bias)
            pred = (h @ self.head + self.offset)[:,:x.shape[1]][:,subset]
            valid = seen[:,subset]
            residual = (x[:,subset]-pred)[valid]
            baseline = np.sum(x[:,subset][valid]**2)
            result["recon_"+name] = 1.-(residual@residual)/baseline if baseline>0 else np.nan
        return result

"""Paired comparisons for the fixed V61 hypothesis."""
import numpy as np
import pandas as pd

from v48 import data
from v53 import __main__ as audit
from v57.__main__ import PAIRED_COLUMNS
from v59.__main__ import LAM
from .model import BASE, NAMES, PRIMARY, REFERENCE

PROTOCOL = 'v61_temporal_bounded_v1'
SEEDS = {'fresh_a': (49157, 50177), 'fresh_b': (51193, 52201)}
BOOT_SEED = 202661
MIN_DRAWS = 2000
MIN_GAIN = .002
MIN_WINS = 8
DOMAIN_FLOOR = -.005
CONTROLS = [name for name in NAMES if name != PRIMARY]


def evaluate(patients, predictions):
    """Compare only pairs from the same query cohort, after prediction."""
    if not patients.index.equals(predictions.index):
        raise ValueError('Misaligned evaluation rows')
    i, j = audit.pairs(patients)
    credit = audit.credit(predictions[NAMES].to_numpy(), i, j)
    scores = dict(zip(NAMES, credit.mean(axis=0)))
    anchor = predictions[BASE].to_numpy()
    near = np.abs(anchor[i] - anchor[j]) <= 2 * LAM + 1e-12
    early = patients.PROGRESSDAY.to_numpy()[i] - data.LANDMARK <= 365
    for name in (PRIMARY, REFERENCE, 'v61_late_bounded'):
        if np.any(credit[~near, NAMES.index(name)] != credit[~near, NAMES.index(BASE)]):
            raise ValueError(f'Far-pair preservation failed for {name}')

    strata = {'near': near, 'far': ~near, 'early': early, 'late': ~early,
              'near_early': near & early, 'near_late': near & ~early}
    details = []
    for baseline in (REFERENCE, BASE):
        change = credit[:, NAMES.index(PRIMARY)] - credit[:, NAMES.index(baseline)]
        for name, mask in strata.items():
            d = change[mask]
            if len(d):
                details.append(dict(model=PRIMARY, baseline=baseline, stratum=name, pairs=len(d),
                                    gain=d.mean(), rescue=np.maximum(d, 0).mean(),
                                    damage=np.maximum(-d, 0).mean()))
    return dict(pairs=len(i), **scores), details, (i, j, credit)


def bootstrap(n, blocks, draws):
    """One multiplicity per patient per draw, shared across folds, seeds and heads."""
    if not draws:
        return pd.DataFrame(columns=PAIRED_COLUMNS)
    counts = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1/n), size=draws)
    rows = []
    for split, group in blocks.items():
        total = np.zeros((draws, len(CONTROLS)))
        observed = []
        for i, j, credit in group:
            delta = credit[:, [NAMES.index(PRIMARY)]] - credit[:, [NAMES.index(k) for k in CONTROLS]]
            observed.append(delta.mean(axis=0))
            for start in range(0, draws, 32):
                sample = counts[start:start+32]
                weights = sample[:, i] * sample[:, j]
                denominator = weights.sum(axis=1, keepdims=True)
                total[start:start+len(sample)] += (weights @ delta) / np.where(
                    denominator > 0, denominator, np.nan)
        # A draw must support every fold. Never silently drop individual folds.
        valid = total[np.isfinite(total).all(axis=1)] / len(group)
        if not len(valid):
            raise ValueError(f'No valid paired samples for {split}')
        low, high = np.quantile(valid, [.025, .975], axis=0)
        observed = np.asarray(observed)
        for k, baseline in enumerate(CONTROLS):
            rows.append(dict(split=split, model=PRIMARY, baseline=baseline,
                             gain=observed[:, k].mean(), lower=low[k], upper=high[k],
                             wins=int((observed[:, k] > 0).sum()), folds=len(group), draws=len(valid)))
        print(f'bootstrap {split} done, {len(valid)}/{draws} valid', flush=True)
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def gate(mode, folds, domains, paired):
    """Validate the actual grid before evaluating the prespecified V59 comparison."""
    full = mode == 'full'
    expected = {(s, seed, k) for s, seeds in SEEDS.items() for seed in seeds for k in range(1, 6)}
    smoke = {(s, seeds[0], 1) for s, seeds in SEEDS.items()}
    audit.check_keys(folds, audit.KEYS, expected if full else smoke, 'V61 folds')
    exclusions = {(f'{axis}={v}',) for axis in data.AXES for v in (0, 1)}
    audit.check_keys(domains, ['domain'], exclusions if full else set(), 'V61 domains')
    comparisons = {(s, PRIMARY, baseline) for s in SEEDS for baseline in CONTROLS}
    audit.check_keys(paired, ['split', 'model', 'baseline'],
                     comparisons if full else set(), 'V61 paired')
    for table in (folds, domains):
        if len(table) and not ((table[NAMES] >= 0) & (table[NAMES] <= 1)).all().all():
            raise ValueError('Invalid C-index')
    q = paired[paired.baseline == REFERENCE].set_index('split')
    gain = folds[PRIMARY] - folds[REFERENCE]
    by_split = gain.groupby(folds.split).mean()
    wins = gain.gt(0).groupby(folds.split).sum()
    seeds = gain.groupby([folds.split, folds.seed]).mean()
    domain_gain = domains[PRIMARY] - domains[REFERENCE]
    if full:
        if (not paired.folds.eq(10).all() or not np.isfinite(paired[['lower', 'upper']]).all().all()
                or (paired.lower > paired.upper).any()):
            raise ValueError('Invalid paired comparison')
        audit.close(q.loc[by_split.index, 'gain'], by_split, 'V61 gains')
        audit.close(q.loc[wins.index, 'wins'], wins, 'V61 wins')
    checks = dict(
        full_grid=full,
        material_gain=bool(full and by_split.ge(MIN_GAIN).all()),
        intervals=bool(full and q.draws.ge(MIN_DRAWS).all() and q.lower.gt(0).all()),
        fold_wins=bool(full and wins.ge(MIN_WINS).all()),
        seed_consistency=bool(full and seeds.gt(0).all()),
        transport=bool(full and domain_gain.mean() >= 0 and domain_gain.min() >= DOMAIN_FLOOR),
    )
    return dict(protocol=PROTOCOL, mode=mode, primary=PRIMARY, baseline=REFERENCE,
                folds=len(folds), domain_holdouts=len(domains), checks=checks,
                research_signal=all(checks.values()), promote=False, submission_ready=False,
                gain_over_v59=by_split.to_dict(), wins_over_v59=wins.to_dict(),
                conditional_lower_over_v59=q.lower.to_dict(),
                seed_gain_over_v59={f'{s}/{k}': float(v) for (s, k), v in seeds.items()},
                domain_mean_gain_over_v59=float(domain_gain.mean()) if full else None,
                domain_worst_gain_over_v59=float(domain_gain.min()) if full else None,
                gain_over_v54=(folds[PRIMARY] - folds[BASE]).groupby(folds.split).mean().to_dict(),
                note='Fixed equal-weight temporal pool. All other combinations are diagnostic. '
                     'Batch ranks on reused registry patients and overlapping domains. '
                     'Intervals condition on the fits and omit model selection uncertainty.')

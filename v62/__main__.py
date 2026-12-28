"""One local run for matched registry scores and a notebook-format preview."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from . import build
from .inference import submit
from .model import comparable, predict
from .panel import LABELS, TABLES, load_panel

# Match two existing grids. The saved scores never enter a fit.
GRIDS = {
    'v46': {'registry_a': [8101, 9203], 'registry_b': [10301, 11411]},
    'v61': {'fresh_a': [49157, 50177], 'fresh_b': [51193, 52201]},
}
REFERENCES = {
    'v46': ('v46_fresh_registry_shrinkage_v1', 'train_files',
            {'v45_primary': 'V46', 'v27_registry': 'V27'}),
    'v61': ('v61_temporal_bounded_v1', 'source_files',
            {'v59_fixed': 'V59', 'v61_temporal_bounded': 'V61', 'v54_primary': 'V54'}),
}
KEYS = ['split', 'seed', 'fold']
SIZES = ['fit_n', 'target_n', 'pairs']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root):
    return {k: sha(root / k) for k in ['train.csv', *(f'train/{n}.csv' for n in TABLES)]}


def score(p, x, a, b):
    risk, info = predict(x.loc[a], p.loc[a, LABELS], x.loc[b])
    held = p.loc[b]
    if not risk.index.equals(held.index):
        raise ValueError('Held-out patient order changed')
    i, j = comparable(held.PROGRESSDAY.to_numpy(), held.PROGRESS.to_numpy())
    values = risk.to_numpy()
    c = ((values[i] > values[j]) + .5 * (values[i] == values[j])).mean(axis=0)
    return dict(fit_n=len(a), target_n=len(b), pairs=len(i), V62=c[0],
                shared_on_registry=c[1], iterations=info['iterations'])


def evaluate(p, x, flags):
    folds, domains = [], []
    for version, grid in GRIDS.items():
        for split, seeds in grid.items():
            for seed in seeds:
                cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                for k, (a, b) in enumerate(cv.split(p, p.PROGRESS), 1):
                    result = score(p, x, p.index[a], p.index[b])
                    folds.append(dict(grid=version, split=split, seed=seed, fold=k, **result))
                print(f'{split} {seed} V62 registry C={np.mean([r["V62"] for r in folds[-5:]]):.6f}',
                      flush=True)
    for axis in flags:
        for value in (0, 1):
            mask = flags[axis].eq(value)
            result = score(p, x, p.index[~mask], p.index[mask])
            domains.append(dict(domain=f'{axis}={value}', **result))
    return pd.DataFrame(folds), pd.DataFrame(domains)


def comparison(path, version, raw, folds, domains):
    """Verify the saved aggregate benchmark before matching by split and counts."""
    protocol, key, cols = REFERENCES[version]
    manifest = json.loads((path / 'manifest.json').read_text())
    core = manifest['core']
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (manifest['mode'] != 'full' or manifest['signature'] != digest or core['protocol'] != protocol
            or core['seeds'] != GRIDS[version] or core[key] != raw):
        raise ValueError(f'{version} manifest or training inputs do not match')
    tables = []
    for name, frame, keys in [('folds.csv', folds[folds.grid == version], KEYS),
                              ('domain_holdouts.csv', domains, ['domain'])]:
        if sha(path / name) != manifest['output_sha256'][name]:
            raise ValueError(f'Changed benchmark file {version}/{name}')
        old = pd.read_csv(path / name)
        joined = frame.merge(old[keys + SIZES + list(cols)].rename(columns=cols),
                             on=keys + SIZES, validate='one_to_one')
        if len(joined) != len(frame) or len(old) != len(frame):
            raise ValueError(f'{version} partitions differ')
        for ref in cols.values():
            if not joined[ref].between(0, 1).all():
                raise ValueError(f'Invalid {ref} scores')
        tables.append(joined)
    return tables


def summarize(artifacts, raw, folds, domains):
    rows, checks = [], []
    for version, grid in GRIDS.items():
        path = artifacts / version / 'full'
        if not (path / 'manifest.json').is_file():
            print(f'No {version} benchmark available under {path}. Standalone scores only.')
            checks.append(False)
            continue
        old, hold = comparison(path, version, raw, folds, domains)
        primary = next(iter(REFERENCES[version][2].values()))
        for ref in REFERENCES[version][2].values():
            for split, g in [(s, old[old.split == s]) for s in grid] + [('domains', hold)]:
                d = g.V62 - g[ref]
                rows.append(dict(split=split, benchmark=ref, V62=g.V62.mean(),
                                 reference=g[ref].mean(), gain=d.mean(), wins=int((d > 0).sum()),
                                 total=len(d), worst=d.min()))
                if ref == primary:
                    checks.append(bool(d.mean() >= 0 and d.min() >= -.005) if split == 'domains'
                                  else bool(d.mean() > 0 and (d > 0).sum() > len(d) / 2))
    comparisons = pd.DataFrame(rows, columns=['split', 'benchmark', 'V62', 'reference',
                                              'gain', 'wins', 'total', 'worst'])
    return comparisons, 'REVIEW' if all(checks) else 'HOLD'


def run(root, artifacts):
    root, artifacts = Path(root).resolve(), Path(artifacts).resolve()
    if artifacts.is_relative_to(root) or root.is_relative_to(artifacts):
        raise ValueError('Keep raw and artifact directories separate')
    build.verify()
    start = perf_counter()
    raw = inputs(root)
    p, x, flags = load_panel(root, 'train')
    print(f'V62 registry: {len(p)} patients, {int(p.PROGRESS.sum())} events. '
          'One fixed model, 40 matched folds and six holdouts.', flush=True)
    with threadpool_limits(limits=1):
        folds, domains = evaluate(p, x, flags)
    if inputs(root) != raw:
        raise ValueError('Training data changed during validation')
    summary = folds.groupby('split', sort=False)[['V62', 'shared_on_registry']].mean().reset_index()
    paired, action = summarize(artifacts, raw, folds, domains)
    dest = artifacts / 'v62'
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / 'results'
        stage.mkdir()
        # The local test file is a format preview. Never use its predictions for CV.
        preview = submit(root, stage / 'preview.csv')
        if inputs(root) != raw:
            raise ValueError('Training data changed during preview')
        for name, table in [('summary', summary), ('folds', folds), ('domain_holdouts', domains),
                            ('comparison', paired)]:
            table.to_csv(stage / (name + '.csv'), index=False)
        decision = dict(action=action, registry_c=float(folds.V62.mean()), folds=len(folds),
                        domains=len(domains), preview_rows=len(preview), trial_score=None,
                        submitted=False, notebook_sha256=sha(build.UPLOAD / build.BOOK),
                        source_files=raw)
        (stage / 'choice.json').write_text(json.dumps(decision, indent=2) + '\n')
        # A second run keeps the previous results, even if the first ended early.
        path = dest / 'full'
        if path.exists():
            path = dest / ('run-' + Path(tmp).name)
        stage.rename(path)
    print(summary.to_string(index=False))
    if not paired.empty:
        print(paired.to_string(index=False))
    print(f'V62 registry mean {folds.V62.mean():.6f} | {action} | trial C unknown | '
          f'{perf_counter()-start:.1f}s\nReports: {path}\nNotebook: {build.UPLOAD / build.BOOK}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.artifacts)


if __name__ == '__main__':
    main()

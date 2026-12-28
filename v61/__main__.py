"""V61 temporal complementary risk refinement, registry evaluation only."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v48 import data
from v52 import features
from v53 import __main__ as audit
from v55 import encoding
from v57 import __main__ as prev
from . import evaluation as ev, model

OUTPUT = Path('artifacts/v61')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'full'))
    parser.add_argument('--root', type=Path, default=Path('data/raw'))
    parser.add_argument('--cache', type=Path, default=OUTPUT / 'cache')
    parser.add_argument('--dest', type=Path)
    parser.add_argument('--draws', type=int, default=ev.MIN_DRAWS)
    args = parser.parse_args(argv)
    if args.mode == 'full' and args.draws < ev.MIN_DRAWS:
        parser.error(f'Full requires at least {ev.MIN_DRAWS} draws')
    if args.dest is None:
        args.dest = OUTPUT / args.mode
    return args


def provenance(root):
    parent = Path(__file__).resolve().parents[1]
    versions = (48, 49, 50, 51, 52, 53, 54, 55, 57, 59, 61)
    code = {str(p.relative_to(parent)): prev.sha(p) for v in versions
            for p in sorted((parent / f'v{v}').glob('*.py')) if not p.name.startswith('test_')}
    upstream = prev.provenance(root)
    return dict(protocol=ev.PROTOCOL, source_files=upstream['source_files'], code=code,
                versions=upstream['versions'], seeds=ev.SEEDS, bootstrap_seed=ev.BOOT_SEED,
                primary=model.PRIMARY, baseline=model.REFERENCE,
                horizons=model.HORIZONS, weights=model.POOL, late_weights=model.LATE,
                l2=model.L2, lam=model.fixed.LAM, tau=model.fixed.TAU,
                gates=dict(min_draws=ev.MIN_DRAWS, min_gain=ev.MIN_GAIN,
                           min_wins=ev.MIN_WINS, domain_floor=ev.DOMAIN_FLOOR))


def jobs(cohort, mode):
    p = cohort.patients
    for split, seeds in ev.SEEDS.items():
        for seed in seeds if mode == 'full' else seeds[:1]:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (a, b) in enumerate(cv.split(p, p.PROGRESS), 1):
                yield dict(split=split, seed=seed, fold=fold), p.index[a], p.index[b], seed*100 + fold
                if mode == 'smoke':
                    break
    if mode == 'full':
        for name, a, b, seed in prev.domain_jobs(cohort):
            yield dict(domain=name), a, b, seed


def validate(f, report, source, query):
    if (not f.index.equals(query) or list(f.columns) != model.NAMES
            or not np.isfinite(f.to_numpy(float)).all()):
        raise ValueError('Invalid V61 prediction capture')
    if [r['horizon'] for r in report] != list(model.HORIZONS):
        raise ValueError('Missing temporal horizon')
    for r in report:
        if (min(r['cases'], r['controls']) < 5 or r['unknown'] < 0
                or r['cases'] + r['controls'] + r['unknown'] != len(source)
                or r['min_encoding_horizons'] < 1 or not 0 < r['effective_n'] <= len(source) + 1e-8):
            raise ValueError('Invalid source support')
    curve = np.ascontiguousarray(f[model.HEADS].to_numpy())
    expected = model.fuse(f[model.BASE], f['v55_marginal'], curve)
    audit.close(f.to_numpy(), expected, 'V61 fusion replay')


def capture(original, cohort, fields, identity, a, b, seed, cache, signature):
    prev.check_partition(cohort.patients, a, b)
    # Mode and draw count do not affect an individual fit. Include patient order.
    job = dict(signature=signature, identity=identity, fit_seed=seed,
               source=prev.digest(a.tolist()), target=prev.digest(b.tolist()))
    folder = cache / signature / prev.digest(job)
    if folder.exists():
        manifest = json.loads((folder / 'manifest.json').read_text())
        if (manifest['job'] != job or manifest['prediction'] != prev.sha(folder / 'pred.csv')
                or manifest['support'] != prev.sha(folder / 'support.json')):
            raise ValueError(f'V61 cache mismatch in {folder}')
        f = audit.read_csv(folder / 'pred.csv').set_index(data.ID)
        report = json.loads((folder / 'support.json').read_text())
        validate(f, report, a, b)
        return f, report, True

    f, report = model.fit_outer(original, cohort, fields, a, b, seed)
    validate(f, report, a, b)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / 'fit'
        stage.mkdir()
        f.to_csv(stage / 'pred.csv', index_label=data.ID)
        (stage / 'support.json').write_text(prev.dump(report))
        manifest = dict(job=job, prediction=prev.sha(stage / 'pred.csv'),
                        support=prev.sha(stage / 'support.json'))
        (stage / 'manifest.json').write_text(prev.dump(manifest))
        stage.rename(folder)
    return f, report, False


def publish(dest, reports, decision, core, draws):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / 'reports'
        stage.mkdir()
        for name, frame in reports.items():
            frame.to_csv(stage / name, index=False)
        (stage / 'choice.json').write_text(json.dumps(decision, indent=2, allow_nan=False) + '\n')
        manifest = dict(protocol=ev.PROTOCOL, mode=decision['mode'], draws=draws,
                        core=core, signature=prev.digest(core),
                        output_sha256={p.name: prev.sha(p) for p in stage.iterdir()})
        (stage / 'manifest.json').write_text(prev.dump(manifest))
        stage.rename(dest)


def run(args):
    root, dest, cache = (path.resolve() for path in (args.root, args.dest, args.cache))
    for a, b in combinations((root, dest, cache), 2):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError('Raw, output and cache paths must be disjoint')
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f'Choose an empty --dest to preserve {dest}')
    core = provenance(root)
    signature = prev.digest(core)
    original, cohort = data.load_source(root), features.enrich(root)
    p = cohort.patients
    if not p.equals(original.patients) or not cohort.flags.equals(original.flags):
        raise ValueError('Cohort mismatch')
    fields = encoding.code_fields(cohort)
    grid = list(jobs(cohort, args.mode))
    print(f'V61 {args.mode} jobs={len(grid)} signature={signature[:12]} output={dest}', flush=True)
    rows, domains, parts, support, oof, domain_oof = [], [], [], [], [], []
    blocks = {}
    for n, (identity, a, b, seed) in enumerate(grid, 1):
        start = perf_counter()
        label = ' '.join(map(str, identity.values()))
        print(f'[{n}/{len(grid)}] {label} starting', flush=True)
        f, report, hit = capture(original, cohort, fields, identity, a, b, seed, cache, signature)
        scores, details, (i, j, credit) = ev.evaluate(p.loc[b], f)
        row = dict(**identity, fit_n=len(a), target_n=len(b), **scores, cache_hit=hit)
        support.extend(dict(**identity, fit_n=len(a), **r) for r in report)
        parts.extend(dict(**identity, **r) for r in details)
        if 'domain' in identity:
            domains.append(row)
            domain_oof.append(f.reset_index().assign(**identity))
        else:
            rows.append(row)
            oof.append(f.reset_index().assign(**identity))
            pos = p.index.get_indexer(b)
            blocks.setdefault(identity['split'], []).append((pos[i], pos[j], credit))
        print(f'{label} v54={row[model.BASE]:.6f} v59={row[model.REFERENCE]:.6f} '
              f'v61={row[model.PRIMARY]:.6f} cache={hit} {perf_counter()-start:.1f}s', flush=True)

    folds = pd.DataFrame(rows)
    domain = pd.DataFrame(domains, columns=['domain', 'fit_n', 'target_n', 'pairs',
                                          *model.NAMES, 'cache_hit'])
    draws = args.draws if args.mode == 'full' else 0
    paired = ev.bootstrap(len(p), blocks, draws)
    decision = ev.gate(args.mode, folds, domain, paired)
    summary = folds.groupby('split')[model.NAMES].mean().reset_index()
    pair_folds = pd.DataFrame(parts)
    pair_summary = pair_folds.groupby(['split', 'baseline', 'stratum'], as_index=False).agg(
        folds=('gain', 'size'), pairs=('pairs', 'sum'), gain=('gain', 'mean'),
        rescue=('rescue', 'mean'), damage=('damage', 'mean'), wins=('gain', lambda d: (d > 0).sum()))
    reports = {'summary.csv': summary, 'folds.csv': folds, 'domain_holdouts.csv': domain,
               'paired.csv': paired, 'pair_folds.csv': pair_folds, 'pair_summary.csv': pair_summary,
               'horizon_support.csv': pd.DataFrame(support), 'oof.csv': pd.concat(oof, ignore_index=True)}
    if domain_oof:
        reports['domain_oof.csv'] = pd.concat(domain_oof, ignore_index=True)
    if provenance(root) != core:
        raise ValueError('Source files or code changed during evaluation')
    publish(dest, reports, decision, core, draws)
    print(summary.to_string(index=False), json.dumps(decision, indent=2), sep='\n', flush=True)
    return decision


def main():
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(parse_args())


if __name__ == '__main__':
    main()

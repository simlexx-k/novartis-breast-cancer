"""Synthetic V61 tests. No registry or prior artifacts required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v48 import data
from v48.test_v48 import fixture
from v52 import features, model as history
from v53 import __main__ as audit
from v55 import encoding
from v60.__main__ import experts
from . import __main__ as cli, evaluation as ev, model


class ModelTests(unittest.TestCase):
    def test_ipcw_boundaries_and_unsupported_horizon(self):
        t = np.repeat([180., 180., 365., 365., 730., 730., 900.], 6)
        e = np.repeat([1, 0, 1, 0, 1, 0, 0], 6)
        x = np.ones((len(t), 1))
        curve, support = model.temporal_fit(x, x[:2], t, e)
        self.assertEqual([(r['cases'], r['controls'], r['unknown']) for r in support],
                         [(6, 30, 6), (12, 18, 12), (18, 6, 18)])
        # With constant inputs each fit should recover its IPCW case fraction.
        w, y, _ = encoding.ipcw_targets(t, e)
        np.testing.assert_allclose(curve[0], (w*y).sum(0) / w.sum(0), atol=1e-6)
        with self.assertRaisesRegex(ValueError, 'source horizons'):
            model.temporal_fit(x[:-6], x[:2], t[:-6], e[:-6])

    def test_fixed_pool_and_bounds(self):
        rng = np.random.default_rng(61)
        base = np.repeat(np.arange(50), 2)
        expert = rng.normal(size=len(base))
        curve = np.sort(rng.uniform(size=(len(base), 3)), axis=1)
        scores = pd.DataFrame(model.fuse(base, expert, curve), columns=model.NAMES)
        a = audit.rank01(base)
        b = audit.rank01(curve.mean(axis=1))
        np.testing.assert_array_equal(scores.temporal_pooled, b)
        np.testing.assert_array_equal(scores.temporal_late_weighted, audit.rank01(curve @ [.2, .3, .5]))
        np.testing.assert_allclose(scores.temporal_conditional_late,
                                   (curve[:, 2] - curve[:, 1]) / (1 - curve[:, 1]))
        np.testing.assert_allclose(scores[model.PRIMARY], a + .05*np.tanh((b-a)/.15))
        changed = model.fuse(base, -expert, curve)
        np.testing.assert_array_equal(changed[:, -1], scores[model.PRIMARY])
        for name in (model.PRIMARY, model.REFERENCE, 'v61_late_bounded'):
            s = scores[name].to_numpy()
            self.assertLessEqual(np.abs(s-a).max(), .05 + 1e-12)
            self.assertTrue((s[:, None] > s)[a[:, None] - a > .1 + 1e-12].all())
        with self.assertRaisesRegex(ValueError, 'cumulative risks'):
            model.fuse(base, expert, curve[:, ::-1])

    def test_exact_controls_and_heldout_outcome_invariance(self):
        with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1), \
                patch.object(history, 'STAGES', (2,)):
            root = Path(tmp)
            fixture(root, n=240, extra=3)
            original, c = data.load_source(root), features.enrich(root)
            _, a, b, seed = next(cli.jobs(c, 'smoke'))
            reference = experts(original, c, a, b, seed)
            f, report = model.fit_outer(original, c, encoding.code_fields(c), a, b, seed)
            np.testing.assert_array_equal(f.iloc[:, :4], reference)
            for cohort in (original, c):
                cohort.patients.loc[b, 'PROGRESS'] = 1 - cohort.patients.loc[b, 'PROGRESS']
                cohort.patients.loc[b, 'PROGRESSDAY'] += 2000
            again, report2 = model.fit_outer(original, c, encoding.code_fields(c), a, b, seed)
            pd.testing.assert_frame_equal(f, again, check_exact=True)
            self.assertEqual(report, report2)
            self.assertTrue((np.diff(f[model.HEADS], axis=1) >= 0).all())


class EvaluationTests(unittest.TestCase):
    def test_strata_use_named_baselines_and_event_day(self):
        p = pd.DataFrame({'PROGRESSDAY': [464, 465, 800], 'PROGRESS': [1, 1, 0]})
        f = pd.DataFrame(0., index=p.index, columns=model.NAMES)
        f[model.BASE] = [.5, .55, .51]
        f[model.REFERENCE] = [.52, .54, .51]
        f[model.PRIMARY] = [.54, .52, .53]
        _, parts, _ = ev.evaluate(p, f)
        result = {(r['baseline'], r['stratum']): r for r in parts}
        self.assertEqual(result[model.BASE, 'early']['gain'], 1.)
        self.assertEqual(result[model.REFERENCE, 'early']['gain'], .5)
        self.assertEqual(result[model.REFERENCE, 'late']['gain'], -1.)
        for row in parts:
            self.assertAlmostEqual(row['gain'], row['rescue'] - row['damage'])
        f[model.BASE] = [.1, .9, .2]
        with self.assertRaisesRegex(ValueError, 'Far-pair'):
            ev.evaluate(p, f)

    def test_paired_draws_share_multiplicities(self):
        n, draws = 7, 257
        group = []
        for offset in (0, 1):
            i = np.array([0, 1, 2]) + offset
            j = np.array([2, 3, 4]) + offset
            credit = np.full((3, len(model.NAMES)), .5)
            credit[:, -1] = [1., .5, 0.] if offset == 0 else [0., 1., .5]
            group.append((i, j, credit))
        paired = ev.bootstrap(n, {'fresh_a': group}, draws)
        rr = np.random.default_rng(ev.BOOT_SEED)
        got = []
        for count in rr.multinomial(n, np.full(n, 1/n), size=draws):
            d = []
            for i, j, credit in group:
                w = count[i] * count[j]
                if w.sum():
                    d.append(np.average(credit[:, -1] - credit[:, 0], weights=w))
            if len(d) == 2:
                got.append(np.mean(d))
        self.assertTrue(paired.draws.eq(len(got)).all())
        np.testing.assert_allclose(paired.lower, np.quantile(got, .025))
        np.testing.assert_allclose(paired.upper, np.quantile(got, .975))

    def test_gate_checks_every_family_and_rejects_duplicates(self):
        row = dict.fromkeys(model.NAMES, .6)
        row[model.PRIMARY] += .004
        folds = pd.DataFrame([dict(split=s, seed=k, fold=f, **row) for s, seeds in ev.SEEDS.items()
                              for k in seeds for f in range(1, 6)])
        domains = pd.DataFrame([dict(domain=f'{axis}={v}', **row)
                                for axis in data.AXES for v in (0, 1)])
        paired = pd.DataFrame([dict(split=s, model=model.PRIMARY, baseline=b, gain=.004, wins=10,
                                    lower=.001, upper=.007, draws=2000, folds=10)
                               for s in ev.SEEDS for b in ev.CONTROLS])
        decision = ev.gate('full', folds, domains, paired)
        self.assertTrue(decision['research_signal'])
        self.assertFalse(decision['promote'] or decision['submission_ready'])
        mask = (paired.split == 'fresh_b') & (paired.baseline == model.REFERENCE)
        for key, value in [('lower', 0.), ('draws', 1999)]:
            bad = paired.copy()
            bad.loc[mask, key] = value
            self.assertFalse(ev.gate('full', folds, domains, bad)['research_signal'])
        domains.loc[0, model.PRIMARY] = .594
        self.assertFalse(ev.gate('full', folds, domains, paired)['checks']['transport'])
        folds.loc[1] = folds.loc[0]
        with self.assertRaisesRegex(ValueError, 'keys'):
            ev.gate('full', folds, domains, paired)


def fake_fit(original, c, fields, a, b, seed):
    """Fast, label-free orchestration fixture for CLI tests."""
    rng = np.random.default_rng(seed)
    curves = np.sort(rng.uniform(size=(len(b), 3)), axis=1)
    values = model.fuse(rng.normal(size=len(b)), rng.normal(size=len(b)), curves)
    support = [dict(horizon=h, cases=10, controls=len(a)-10, unknown=0, effective_n=len(a),
                    min_encoding_horizons=3) for h in model.HORIZONS]
    return pd.DataFrame(values, index=b, columns=model.NAMES), support


class RunnerTests(unittest.TestCase):
    def test_v61_paths_and_draw_floor(self):
        for mode in ('smoke', 'full'):
            args = cli.parse_args([mode])
            self.assertEqual(args.dest, Path('artifacts/v61') / mode)
            self.assertEqual(args.cache, Path('artifacts/v61/cache'))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.parse_args(['full', '--draws', '1999'])

    def test_smoke_full_cache_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(model, 'fit_outer', side_effect=fake_fit) as fit, \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / 'data'
            root.mkdir()
            fixture(root)
            cache = Path(tmp) / 'cache'

            def run(mode, name):
                return cli.run(cli.parse_args([mode, '--root', str(root), '--cache', str(cache),
                                               '--dest', str(Path(tmp) / name)]))

            self.assertFalse(run('smoke', 'smoke')['research_signal'])
            self.assertEqual(fit.call_count, 2)
            with self.assertRaises(FileExistsError):
                run('smoke', 'smoke')
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                run('smoke', 'data/subdir')
            decision = run('full', 'full')
            self.assertTrue(decision['checks']['full_grid'])
            self.assertEqual(fit.call_count, 26)
            path = Path(tmp) / 'full'
            self.assertEqual(pd.read_csv(path / 'folds.csv').cache_hit.sum(), 2)
            self.assertEqual(len(pd.read_csv(path / 'horizon_support.csv')), 78)
            self.assertEqual(len(pd.read_csv(path / 'oof.csv')), 4*150)
            self.assertEqual(len(pd.read_csv(path / 'domain_oof.csv')), 3*150)
            manifest = json.loads((path / 'manifest.json').read_text())
            for name, digest in manifest['output_sha256'].items():
                self.assertEqual(audit.sha(path / name), digest)
            self.assertEqual(run('full', 'replay'), decision)
            self.assertEqual(fit.call_count, 26)
            next(cache.rglob('support.json')).write_text('[]')
            with self.assertRaisesRegex(ValueError, 'cache mismatch'):
                run('full', 'corrupt')


if __name__ == '__main__':
    unittest.main()

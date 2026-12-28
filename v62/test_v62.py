"""Independent numerical and notebook tests on fabricated patients."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import approx_fprime
from threadpoolctl import threadpool_limits

from v48.test_v48 import fixture
from . import __main__ as cli, build, inference, model, panel


def synthetic(root, n=128):
    root.mkdir(exist_ok=True, parents=True)
    p = fixture(root, n=n + 6, extra=1)
    rng = np.random.default_rng(62)
    p[panel.SITES] = rng.binomial(1, .35, size=(len(p), 6))
    p['STAGEINIT'] = rng.choice([1, 3, 4, 8], len(p))
    p['MHCOUNT'] = rng.integers(0, 7, len(p))
    p['USUBJID'] = [f'{k:07}' for k in range(len(p))]
    p.iloc[:n].to_csv(root/'train.csv', index=False)
    q = p.iloc[n:].drop(columns=panel.LABELS).copy()
    q['STUDYTYPE'] = [1, 2, 1, 2, 1, 2]
    q.to_csv(root/'test.csv', index=False)
    q[[panel.ID]].iloc[::-1].assign(prediction=0.).to_csv(root/'sample_submission.csv', index=False)
    (root/'test').mkdir()
    for name in panel.TABLES:
        rows = pd.read_csv(root/'train'/f'{name}.csv')
        rows[panel.ID] = rows[panel.ID].str[1:].str.zfill(7)
        if name == 'ECOG':
            rows['ECOG'] = rng.integers(0, 3, len(rows))
        is_test = rows[panel.ID].isin(q[panel.ID])
        rows.loc[~is_test].to_csv(root/'train'/f'{name}.csv', index=False)
        rows.loc[is_test].to_csv(root/'test'/f'{name}.csv', index=False)


class RiskTests(unittest.TestCase):
    def test_joint_value_and_gradient_with_tied_failures_and_censoring(self):
        t = np.array([9, 2, 6, 2, 2, 4, 9, 1.])
        e = np.array([0, 1, 1, 1, 0, 0, 1, 0])
        z = np.array([.1, .4, -.6, .8, -.4, .2, -.9, .6])
        def brute(s):
            cox = -s[e == 1].sum()
            for u in np.unique(t[e == 1]):
                events = (t == u) & (e == 1)
                for k in range(events.sum()):
                    cox += np.log(np.exp(s[t >= u]).sum()
                                  - k * np.exp(s[events]).mean())
            terms = [np.logaddexp(0., s[j] - s[i]) for i in range(len(s)) for j in range(len(s))
                     if e[i] and (t[i] < t[j] or (t[i] == t[j] and not e[j]))]
            return .5 * (cox / e.sum() + np.mean(terms))
        loss = model.loss_function(t, e)
        value, grad = loss(z)
        self.assertAlmostEqual(value, brute(z), places=12)
        np.testing.assert_allclose(grad, approx_fprime(z, brute, 1e-7), atol=1e-7)
        self.assertAlmostEqual(loss(z + 90)[0], value, places=12)
        self.assertAlmostEqual(grad.sum(), 0., places=12)
        with self.assertRaisesRegex(ValueError, 'comparable'):
            model.loss_function(t, np.zeros_like(t))

    def test_direction_unknowns_and_source_isolation(self):
        a = np.linspace(-2., 2., 60)
        x = pd.DataFrame({(group, 'value'): a for group in model.MASS})
        x['baseline', 'cat_group'] = np.where(a > 0, 1, 2)
        y = pd.DataFrame({'PROGRESSDAY': 600 - 50*a, 'PROGRESS': 1}, index=x.index)
        q = x.iloc[[2, 28, 58]].copy()
        q.index = [102, 128, 158]
        scores, _ = model.predict(x, y, q)
        self.assertTrue(scores.registry.is_monotonic_increasing)
        before = model.predict(x, y, q.iloc[:1])[0]
        pd.testing.assert_frame_equal(scores.iloc[:1], before, check_exact=False, atol=1e-9)
        q['context', 'value'] *= -1
        again, _ = model.predict(x, y, q)
        np.testing.assert_allclose(again.shared, scores.shared)
        self.assertGreater(np.max(np.abs(again.registry - scores.registry)), .001)
        q['baseline', 'cat_group'] = [777, np.nan, 2]
        q.iloc[0] = q.iloc[1]
        q.loc[102, ('baseline', 'cat_group')] = 777
        got, _ = model.predict(x, y, q)
        self.assertAlmostEqual(got.shared.loc[102], got.shared.loc[128])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            model.predict(x, y, x.iloc[:2])
        with self.assertRaisesRegex(ValueError, 'Misaligned'):
            model.predict(x, y.iloc[::-1], q)

    def test_study_routing_ties_and_singletons(self):
        f = pd.DataFrame(dict(registry=[1, 2, 2, 4, 8], shared=[3, 2, 1, 0, 7]))
        s = pd.Series([1, 2, 2, 1, 2])
        np.testing.assert_allclose(inference.route(f, s), [1, .5, .5, .5, 1])
        one = inference.route(f.iloc[:1], s.iloc[:1])
        self.assertEqual(one.iloc[0], .5)
        for value, name in [(1, 'shared'), (2, 'registry')]:
            expected = f[name].rank(pct=True, method='average')
            np.testing.assert_array_equal(inference.route(f, s*0+value), expected)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.root = self.home/'data/raw'
        synthetic(self.root)

    def test_leakage_dates_and_empty_survey(self):
        p, x, _ = panel.load_panel(self.root, 'train')
        p.PROGRESS = 1 - p.PROGRESS
        p.PROGRESSDAY += 100
        p['UNREVIEWED'] = 987654
        p.to_csv(self.root/'train.csv')
        _, again, _ = panel.load_panel(self.root, 'train')
        pd.testing.assert_frame_equal(x, again, check_exact=True)
        with self.assertRaisesRegex(ValueError, 'Strip outcomes'):
            panel.make_panel(p, {})
        query = pd.read_csv(self.root/'test.csv', dtype={panel.ID: str})
        query.drop(columns=panel.CONTEXT + panel.COUNTS, errors='ignore').to_csv(
            self.root/'test.csv', index=False)
        for name in ['QS1', 'QS2', 'PriorSUR', 'PriorMED', 'ECG']:
            pd.DataFrame(columns=[panel.ID, *panel.TABLES[name]]).to_csv(
                self.root/'test'/f'{name}.csv', index=False)
        result = inference.submit(self.root, self.home/'empty.csv')
        self.assertTrue(result.between(0, 1).all())
        path = self.root/'test/VS.csv'
        f = pd.read_csv(path, dtype={panel.ID: str})
        f.loc[0, 'VSTESTDAY'] = 100
        f.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'post-landmark'):
            panel.load_panel(self.root, 'test')
        f['VSTESTDAY'] = 99
        f['PROGRESS'] = 1
        f.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'Outcome'):
            panel.load_panel(self.root, 'test')

    def test_actual_notebook_end_to_end(self):
        build.verify()
        meta = json.loads((build.UPLOAD/build.META).read_text())
        self.assertEqual(meta['is_private'], 'true')
        self.assertEqual(meta['enable_internet'], 'false')
        self.assertEqual(meta['dataset_sources'], [])
        book = json.loads((build.UPLOAD/build.BOOK).read_text())
        expected = self.home/'expected.csv'
        inference.submit(self.root, expected)
        old = Path.cwd()
        try:
            os.chdir(self.home)
            namespace = {}
            for cell in book['cells']:
                if cell['cell_type'] == 'code':
                    self.assertFalse(cell['outputs'])
                    code = ''.join(cell['source'])
                    self.assertNotIn('from v', code)
                    exec(compile(code, cell['id'], 'exec'), namespace)
            self.assertEqual(Path('submission.csv').read_bytes(), expected.read_bytes())
            with self.assertRaises(FileExistsError):
                inference.submit(self.root)
        finally:
            os.chdir(old)
        ids = pd.read_csv(expected, dtype={panel.ID: str})[panel.ID]
        self.assertEqual(ids.tolist(), [f'{i:07}' for i in reversed(range(128, 134))])

    def test_invalid_template_and_unknown_study_fail_before_output(self):
        output = self.home/'output.csv'
        template = self.root/'sample_submission.csv'
        s = pd.read_csv(template, dtype={panel.ID: str})
        s.iloc[0] = s.iloc[-1]
        s.to_csv(template, index=False)
        with self.assertRaisesRegex(ValueError, 'Sample'):
            inference.submit(self.root, output)
        self.assertFalse(output.exists())
        f = pd.read_csv(self.root/'test.csv', dtype={panel.ID: str})
        f.loc[0, 'STUDYTYPE'] = 3
        f.to_csv(self.root/'test.csv', index=False)
        with self.assertRaisesRegex(ValueError, 'cohort'):
            panel.load_panel(self.root, 'test')

    def test_full_grid_and_benchmark_integrity(self):
        artifacts = self.home/'artifacts'
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            dest = cli.run(self.root, artifacts)
        folds = pd.read_csv(dest/'folds.csv')
        domains = pd.read_csv(dest/'domain_holdouts.csv')
        self.assertEqual((len(folds), len(domains)), (40, 6))
        self.assertTrue(folds.groupby('seed').target_n.sum().eq(128).all())
        self.assertEqual(json.loads((dest/'choice.json').read_text())['action'], 'HOLD')
        raw = cli.inputs(self.root)
        # Fabricated comparisons exercise both legacy report layouts.
        for version, (protocol, files, cols) in cli.REFERENCES.items():
            folder = artifacts/version/'full'
            folder.mkdir(parents=True)
            core = {'protocol': protocol, 'seeds': cli.GRIDS[version], files: raw}
            signature = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            m = dict(core=core, mode='full', signature=signature, output_sha256={})
            for name, f in [('folds.csv', folds[folds.grid == version]), ('domain_holdouts.csv', domains)]:
                old = f.drop(columns=['V62']).assign(**{key: f.V62 - .01 for key in cols})
                old.to_csv(folder/name, index=False)
                m['output_sha256'][name] = cli.sha(folder/name)
            (folder/'manifest.json').write_text(json.dumps(m))
        compared, verdict = cli.summarize(artifacts, raw, folds, domains)
        self.assertEqual(verdict, 'REVIEW')
        np.testing.assert_allclose(compared.gain, .01)
        (artifacts/'v46/full/folds.csv').write_text('corrupted')
        with self.assertRaisesRegex(ValueError, 'Changed benchmark'):
            cli.summarize(artifacts, raw, folds, domains)


if __name__ == '__main__':
    unittest.main()

import hashlib
import json
from pathlib import Path
import unittest

import nbformat
import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from .build import OUT, PIN, MARKER, OLD, NEW, INPUTS, extract, verify_v71
from .ranking import registry_teacher, restricted_rank, v71_rank
from .robust import pair_loss, fit_predict, polynomial


class RankingTest(unittest.TestCase):
    def test_trial_identity(self):
        anchor = np.array([.72, .4, .4, .12])
        np.testing.assert_array_equal(v71_rank(anchor, {}, "trial"), anchor)

    def test_zero_and_full(self):
        a = np.arange(1., 17)
        np.testing.assert_array_equal(restricted_rank(a, -a, 0), a/16)
        np.testing.assert_array_equal(restricted_rank(a, -a, 1), a[::-1]/16)
        np.testing.assert_array_equal(restricted_rank([.1], [.2]), [1.])

    def test_bad_inputs(self):
        for b in ([0, np.nan], [0, np.inf], [0], [[0], [1]]):
            with self.assertRaises(ValueError):
                restricted_rank([1, 2], b)
        with self.assertRaises(ValueError):
            v71_rank([.1], {}, "unknown")
        with self.assertRaises(ValueError):
            restricted_rank([], [])

    def test_budget_and_permutation(self):
        rng = np.random.default_rng(71)
        for n in (3, 20, 230, 574):
            a = rng.permutation(n)
            x, y = rng.normal(size=(2, n))
            votes = {"Study model": x, "M": y}
            b = v71_rank(a, votes, "registry")
            i, j = np.triu_indices(n, 1)
            self.assertLessEqual(np.mean(np.sign(a[i]-a[j]) != np.sign(b[i]-b[j])), .08)
            perm = rng.permutation(n)
            swapped = v71_rank(a[perm], {k: v[perm] for k, v in votes.items()}, "registry")
            np.testing.assert_array_equal(b[perm], swapped)
            if n > 20:
                self.assertGreater(np.mean(np.sign(a[i]-a[j]) != np.sign(b[i]-b[j])), .07)

    def test_ties_cost_budget(self):
        self.assertTrue(np.all(restricted_rank([1, 1, 1], [1, 2, 3]) == 2/3))
        np.testing.assert_array_equal(registry_teacher({"Study model": [2,1], "M": [0,1]}), [2,1])

    def test_gradient(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(4, 20, 5))
        args = (x, np.arange(10), np.arange(10,20))
        self.assertLess(check_grad(lambda b: pair_loss(b,*args)[0],
                                   lambda b: pair_loss(b,*args)[1], rng.normal(size=5)), 1e-5)

    def test_quadratic_kernel(self):
        x = np.random.default_rng(52).normal(size=(12, 7))
        z = polynomial(x)
        linear = x @ x.T / x.shape[1]
        np.testing.assert_allclose(z @ z.T, linear + .30 * linear**2, atol=1e-12)

    def test_overlap_rejected(self):
        x = pd.DataFrame({"p_age": [1, 2]})
        y = pd.DataFrame({"PROGRESSDAY": [100,101], "PROGRESS": [1,0]})
        with self.assertRaises(ValueError):
            fit_predict(x, y, x)


class NotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meta = json.loads((OUT / "kernel-metadata.json").read_text())
        cls.meta = meta
        book = nbformat.read(OUT / meta["code_file"], as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, "V71", "exec")
                assert not cell.outputs
        cls.code = extract(book.cells[1].source)
        compile(cls.code, "V71 scorer", "exec")
        cls.extra = cls.code.split("# V71 registry correction\n")[1].split(MARKER)[0].strip()

    def test_offline_and_pinned(self):
        self.assertTrue(self.meta["is_private"])
        self.assertFalse(self.meta["enable_internet"])
        for k, v in INPUTS.items():
            self.assertEqual(self.meta[k], v)
        self.assertEqual(self.extra, Path(__file__).with_name("ranking.py").read_text().strip())
        restored = self.code.replace("# V71 registry correction\n" + self.extra + "\n\n", "")
        restored = restored.replace(NEW, OLD)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(), PIN)

    def test_submission(self):
        sample = pd.DataFrame({"USUBJID":["002","001"],"prediction":[.5,1.]})
        test = pd.DataFrame({"USUBJID":["001","002"],"STUDYTYPE":[2,2]})
        verify_v71(sample, test, sample)
        for bad in (sample.iloc[::-1], sample.assign(prediction=1.0),
                    sample.assign(prediction=[-1.,.5]), sample.assign(prediction=[np.nan,.5]),
                    sample.assign(USUBJID=["001","001"])):
            with self.assertRaises(ValueError):
                verify_v71(sample, test, bad)

    @unittest.skipUnless(Path("artifacts/v70/screen_a/folds.csv").exists(), "local OOF required")
    def test_embedded_on_saved_folds(self):
        ns = {}
        exec(self.extra, ns)
        path = Path("artifacts/v70/screen_a")
        scores = []
        for _, b in pd.read_csv(path/"oof.csv").groupby(["seed", "fold"]):
            votes = {c[5:]: b[c].to_numpy() for c in b if c.startswith("vote_")}
            a = b.stage_final.to_numpy()
            np.testing.assert_array_equal(ns["v71_rank"](a,votes,"trial"), a)
            pred = ns["v71_rank"](a,votes,"registry")
            np.testing.assert_array_equal(pred, v71_rank(a,votes,"registry"))
            from v64.model import pairs, concordance
            scores.append(concordance(pairs(b.t.to_numpy(), b.e.to_numpy()), pred))
        self.assertEqual(len(scores), 10)
        self.assertAlmostEqual(np.mean(scores), .658265, places=6)

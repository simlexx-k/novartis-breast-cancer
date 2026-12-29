"""V65 unit tests run on synthetic patients, without fitting legacy teachers."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from .benchmark import bootstrap, evaluate
from .build import notebook
from .crossfit import path_for, read, selected, splits
from .inference import within_study
from .student import (PANEL, RECIPES, basis, close_pairs, export, fit_students,
                      fit_transform, loss_gradient, score, supervision, transform)
from .teacher import teacher
from v63.__main__ import paired_bootstrap_ci
from v64.model import pairs, concordance


class TestV65(unittest.TestCase):
    def setUp(self):
        pool = threadpool_limits(limits=1)
        self.addCleanup(pool.restore_original_limits)
        self.rng = np.random.default_rng(65)
        ids = pd.Index([f"p{i:03d}" for i in range(160)], name="USUBJID")
        self.x = pd.DataFrame(self.rng.normal(size=(160, 5)), columns=PANEL[:5], index=ids)
        self.x.iloc[::4, 2] = np.nan
        self.y = pd.DataFrame({"PROGRESSDAY": 200+np.exp(5.-self.x.p_age),
                               "PROGRESS":np.arange(160)%2}, index=ids)
        self.soft = pd.DataFrame({"risk":self.x.p_age.rank(pct=True),
                                  "group":np.arange(160)//80},index=ids)

    def test_teacher_partition_and_near_pair_isolation(self):
        queries = []
        for k, a, b in splits(self.y):
            self.assertFalse(len(a.intersection(b)))
            queries.extend(b)
            self.assertNotEqual(path_for(a,b,"sig"),path_for(b,a,"sig"))
            self.assertNotEqual(path_for(a,b,"sig"),path_for(a,b,"other"))
        self.assertCountEqual(queries, self.y.index)
        with self.assertRaises(ValueError):
            teacher(None, self.y, self.y.index[:5], self.soft.group, 1)
        group = self.soft.group.to_numpy()
        i,j = close_pairs(self.x, self.y, group)
        self.assertTrue(len(i)>0)
        np.testing.assert_equal(group[i], group[j])
        y = self.y.copy()
        y.loc[group==0, "PROGRESSDAY"] = 1000.
        a,b = close_pairs(self.x, y, group)
        np.testing.assert_equal(i[group[i]==0],a[group[a]==0])
        np.testing.assert_equal(j[group[j]==0],b[group[b]==0])

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.csv"
            path.write_text("USUBJID,v20\na,0.1\nb,0.5\n")
            path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(read(path,pd.Index(["a","b"])).tolist(),[.1,.5])
            with self.assertRaises(ValueError):
                read(path,pd.Index(["b","a"]))
            path.write_text("USUBJID,v20\na,0.1\nb,0.6\n")
            with self.assertRaises(ValueError):
                read(path,pd.Index(["a","b"]))

    def test_student_objective_gradients(self):
        design = basis(transform(self.x, fit_transform(self.x)))
        labels = supervision(self.x,self.y,self.soft)
        w = self.rng.normal(size=design.shape[1])*.15
        for name, weights in RECIPES.items():
            def fun(v):
                return loss_gradient(v, design, labels, weights)
            err = check_grad(lambda v: fun(v)[0],lambda v: fun(v)[1],w)
            self.assertLess(err,2e-6,name)

    def test_export_parity_and_query_isolation(self):
        self.assertEqual(len(PANEL),51)
        self.assertFalse(any(c.startswith("q_") for c in PANEL))
        st = fit_transform(self.x.iloc[:120])
        z = self.x.iloc[120:].copy()
        design = basis(transform(z,st))
        w = self.rng.normal(size=design.shape[1])
        model = json.loads(json.dumps(export(st,w), allow_nan=False))
        expected = design @ w
        np.testing.assert_allclose(score(z,model),expected, atol=1e-12)
        z.iloc[0] = 1e8
        z["q_SCORE1_mean"] = 900
        np.testing.assert_allclose(score(z,model).to_numpy()[1:],expected[1:],atol=1e-12)

    def test_teacher_ablation(self):
        a = fit_students(self.x,self.y,self.soft)
        b = fit_students(self.x,self.y,self.soft.assign(risk=1-self.soft.risk))
        self.assertEqual(a["hard"], b["hard"])
        self.assertNotEqual(a["v65"], b["v65"])
        self.assertEqual(a["v65"],fit_students(self.x,self.y,self.soft,controls=False)["v65"])
        ij = pairs(self.y.PROGRESSDAY.to_numpy(),self.y.PROGRESS.to_numpy())
        self.assertGreater(concordance(ij,score(self.x,a["v65"])),.94)
        with self.assertRaises(ValueError):
            fit_students(self.x,self.y,self.soft.iloc[::-1])

    def test_rank_alignment(self):
        risk = pd.Series([1.,2.,1.,0.,4.])
        study = pd.Series([1,2,1,1,2])
        np.testing.assert_allclose(within_study(risk,study),[2/3,.25,2/3,1/6,.75])
        with self.assertRaises(ValueError):
            within_study(risk,study[::-1])

    def test_screen_and_full_partitions(self):
        flags = pd.DataFrame({c:self.soft.group for c in ("monitored","surveys","therapy2")})
        for mode, size in (("screen",14),("full",46)):
            grid = list(selected(self.y,flags,mode))
            self.assertEqual(len(grid),size)
            for _,_,_,tr,te in grid:
                for _,a,b in splits(self.y.iloc[tr]):
                    self.assertTrue(a.union(b).equals(self.y.index[tr]))
                    self.assertFalse(len(a.union(b).intersection(self.y.index[te])))

    def test_bootstrap_matches_reference(self):
        out = self.soft.assign(seed=1,fold=1,v63_noqs=self.rng.normal(size=len(self.y)))
        for name in RECIPES:
            out[name] = self.rng.normal(size=len(self.y))
        result = bootstrap(self.y,out,draws=100)
        i,j = pairs(self.y.PROGRESSDAY.to_numpy(), self.y.PROGRESS.to_numpy())
        ref = paired_bootstrap_ci([dict(ids=out.index, df=out, i=i, j=j)],
                                  "v65", "v63_noqs", draws=100, seed=65019)
        np.testing.assert_allclose(result.iloc[0][["gain","lo","hi"]].to_numpy(float),ref)

    def test_standalone_student(self):
        model = fit_students(self.x,self.y,self.soft,controls=False)["v65"]
        scope = {}
        for cell in notebook(model)["cells"][1:-1]:
            code = "".join(cell["source"])
            for dep in ("from v6","from v1","catboost","import torch","import sklearn","peak_reference"):
                self.assertNotIn(dep,code)
            exec(code, scope)
        np.testing.assert_equal(scope["score"](self.x,scope["model"]).to_numpy(),
                                score(self.x,model).to_numpy())


if __name__ == "__main__":
    unittest.main()

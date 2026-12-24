import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import ID, VISITS
from v14 import CONTROL, SEQUENCE, challenge
from v15 import MODELS, fit, horizon_pairs, trends
from v15_experiment import evaluate
from v15_report import bootstrap


class V15Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.ids = pd.Index([f"p{i}" for i in range(120)], name=ID)
        self.p = pd.DataFrame(dict(PROGRESSDAY=rng.integers(100, 720, 120),
                                   PROGRESS=np.arange(120)%2, STUDYTYPE=2), index=self.ids)
        self.h = pd.DataFrame(rng.normal(size=(120, 12)), columns=CONTROL+SEQUENCE, index=self.ids)
        self.h["episodes"] = np.arange(120)%4
        self.v = pd.DataFrame({"trend": rng.normal(size=120)}, index=self.ids)
        self.calls = []

    def predict(self, a, b):
        self.assertFalse(len(a.intersection(b)))
        self.calls.append((a,b))
        return self.v.loc[b, "trend"].rank(pct=True)

    def test_windows(self):
        y = pd.DataFrame(dict(PROGRESSDAY=[110,280,280,281,465,466,500],
                              PROGRESS=[0,1,0,1,1,1,0]))
        early, middle, late = list(horizon_pairs(y))
        self.assertEqual(set(zip(*early)), {(1,j) for j in range(2,7)})
        self.assertEqual(set(middle[0]), {3,4})
        self.assertEqual(list(zip(*late)), [(5,6)])

    def test_visits(self):
        tables = {}
        for name in ("ECOG","VS","QS1","QS2"):
            day, fields = VISITS[name]
            tables[name] = pd.DataFrame({ID:["p0"]*4, day:[0,0,30,60],
                                         **{f:[0,2,2,3] for f in fields}})
        tables["VS"]["WEIGHT"] = [100,100,90,80]
        v = trends(tables, self.ids)
        self.assertAlmostEqual(v.iloc[0].ECOG_trend, 2/3)
        self.assertEqual(v.iloc[0].WEIGHT_persistent, 1)
        self.assertTrue(v.iloc[1].isna().all())
        tables["VS"]["VSTESTDAY"] = 100
        with self.assertRaises(ValueError):
            trends(tables, self.ids)

    def test_v14_equivalence_and_isolation(self):
        y, q = self.p.iloc[:90], self.ids[90:]
        result = fit(y, self.h, self.v, q, self.predict, 75)
        self.assertEqual(len(self.calls), 4)
        for a,b in self.calls[:3]:
            self.assertEqual(set(a.union(b)), set(y.index))
        control = challenge(y, self.h, q, self.predict, 75)
        np.testing.assert_allclose(result.sequence, control.sequence, atol=1e-12)
        gate = self.h.loc[q,"episodes"].map({0:0,1:0,2:.5,3:1})
        np.testing.assert_allclose(result.coverage, control.probit + gate*(control.sequence-control.probit))
        with self.assertRaises(ValueError):
            fit(y, self.h, self.v, self.ids[:1], self.predict, 75)

    def test_shared_draws(self):
        frame = pd.DataFrame({name:self.v.trend for name in MODELS})
        frame["stack"] = -frame.probit
        one = bootstrap(self.p, [frame], 50)
        two = bootstrap(self.p, [frame,frame], 50)
        np.testing.assert_allclose(one[["lower","upper"]],two[["lower","upper"]])
        self.assertEqual(one.iloc[0].lower, 0)

    def test_workflow(self):
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        jobs = [("original",42,k,a,b) for k,(a,b) in enumerate(cv.split(self.ids,self.p.PROGRESS),1)]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            evaluate(self.p,self.h,self.v,self.predict,jobs,out,50)
            self.assertEqual(len(pd.read_csv(out/"oof.csv")),120)
            self.assertIn("mixed_coverage", pd.read_csv(out/"summary.csv").group.values)
            self.assertEqual(len(pd.read_csv(out/"paired.csv")),9)

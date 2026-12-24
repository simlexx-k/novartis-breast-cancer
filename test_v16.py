import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from nested_transfer import DOMAINS
from v14 import CONTROL, SEQUENCE, challenge
from v16 import (FIXED, MODELS, censor_survival, diagnostics, fit, interactions,
                 pair_weights, select)
from v16_experiment import cached_predict, evaluate


class V16Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(16)
        self.ids = pd.Index([f"id{i}" for i in range(180)])
        self.y = pd.DataFrame(dict(PROGRESSDAY=rng.integers(100,750,180),
                                   PROGRESS=np.arange(180)%2, STUDYTYPE=2),index=self.ids)
        self.h = pd.DataFrame(rng.normal(size=(180,12)),index=self.ids,columns=CONTROL+SEQUENCE)
        self.h["episodes"] = np.arange(180)%4
        self.proxy = pd.DataFrame(rng.random((180,3))>.5,index=self.ids,columns=DOMAINS)
        self.x = interactions(self.h, pd.DataFrame(rng.normal(size=(180,4)),index=self.ids,
                              columns=["p_high_grade","p_pr_neg","e_ECOG_last","p_recurrent_logdx"]))
        self.calls = []

    def predict(self,a,b):
        self.assertFalse(len(a.intersection(b)))
        self.calls.append((a,b))
        return self.x.loc[b,"sites"].rank(pct=True)

    def test_censoring_ties(self):
        y = pd.DataFrame(dict(PROGRESSDAY=[100,100,200,300],PROGRESS=[1,0,0,1]))
        np.testing.assert_allclose(censor_survival(y,[99,100,101,200,201]),[1,1,2/3,2/3,1/3])
        w = pair_weights(y,pd.Series([True]*4),np.array([0,2]),np.array([3,3]),cap=2)
        np.testing.assert_allclose(w,[1,2])

    def test_perfect_diagnostics(self):
        y = self.y
        frame = pd.DataFrame({m:-y.PROGRESSDAY for m in MODELS})
        rows = list(diagnostics(y,y,frame))
        self.assertEqual(len(rows),16)
        for row in rows:
            self.assertAlmostEqual(row["robust"],1)

    def test_selector_fallback(self):
        frame = pd.DataFrame({m:self.x.sites for m in FIXED})
        gate, robust, _ = select([(self.y,frame)],self.proxy)
        self.assertEqual((gate,robust),("probit","probit"))
        frame["two_only"] = -self.y.PROGRESSDAY
        gate, robust, _ = select([(self.y,frame)],self.proxy)
        self.assertEqual((gate,robust),("two_only","two_only"))

    def test_isolation_and_v14(self):
        train,q = self.y.iloc[:135],self.ids[135:]
        scores,trace = fit(train,q,self.x,self.proxy,self.predict,22)
        self.assertEqual(len(self.calls),16)
        for a,b in self.calls[:-1]:
            self.assertFalse(len(q.intersection(a.union(b))))
        control = challenge(train,self.h,q,self.predict,22)
        np.testing.assert_allclose(scores.sequence,control.sequence,atol=1e-12)
        mask = self.h.loc[q,"episodes"]<2
        np.testing.assert_allclose(scores.gate[mask],scores.probit[mask])
        self.assertEqual(trace.chosen_robust.nunique(),1)

    def test_cache_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = self.ids[:135],self.ids[135:]
            cached = cached_predict(self.predict,Path(tmp),"one")
            pd.testing.assert_series_equal(cached(a,b),cached(a,b),check_names=False)
            self.assertEqual(len(self.calls),1)
            cached(a[::-1],b)
            cached(a,b[::-1])
            cached_predict(self.predict,Path(tmp),"two")(a,b)
            self.assertEqual(len(self.calls),4)

    def test_reports(self):
        jobs = [("sample",42,1,np.arange(135),np.arange(135,180))]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            evaluate(self.y,self.h,self.x,self.proxy,self.predict,jobs,out,100)
            self.assertEqual(len(pd.read_csv(out/"paired.csv")),11)
            self.assertIn("mixed_coverage",pd.read_csv(out/"summary.csv").group.values)
            self.assertEqual(len(pd.read_csv(out/"censoring.csv")),16)

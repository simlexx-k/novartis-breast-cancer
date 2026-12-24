import io
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import ID
from v14 import CONTROL, SEQUENCE, challenge, correct, design, pairs, trajectory
from v14_experiment import evaluate, reference


class V14Tests(unittest.TestCase):
    def setUp(self):
        self.med = pd.DataFrame([
            ["a", -30, -25, 1, 1, 4], ["a", -27, -21, 2, 2, 3],
            ["a", -15, -11, 3, 1, 4], ["a", -8, -7, 3, 2, 1],
            ["a", -5, -6, 3, 1, 4], ["b", -2, -1, 2, np.nan, np.nan]],
            columns=[ID, "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDREAS", "PTMEDBRESP"])
        self.sites = pd.Series([3, 1, 0], index=["a", "b", "c"])

    def test_sequences(self):
        h = trajectory(self.med.iloc[::-1], self.sites)
        self.assertEqual(h.episodes.tolist(), [3, 1, 0])
        self.assertTrue(h.loc["b", SEQUENCE].isna().all())
        self.assertTrue(np.isnan(h.loc["b", "signals"]))
        a = h.loc["a"]
        self.assertEqual((a.gap, a.signals, a.signal_interval, a.class_change), (2, 2, 10, 0))
        self.assertAlmostEqual(a.acceleration, np.log(.4)-np.log(.5))
        self.assertAlmostEqual(a.ratio_sites, 3*np.log(.4))

    def test_cutoff(self):
        with self.assertRaises(ValueError):
            trajectory(self.med.assign(PTMEDENDDAY=100), self.sites)

    def test_pairs(self):
        y = pd.DataFrame(dict(PROGRESSDAY=[110,110,110,120], PROGRESS=[1,0,1,0]))
        self.assertEqual(set(zip(*pairs(y))), {(0,1),(0,3),(2,1),(2,3)})

    def test_training_only_scaling(self):
        x, z = design(pd.DataFrame({"x":[1,3]}), pd.DataFrame({"x":[np.nan,100]}))
        np.testing.assert_allclose(x.ravel(), [-1,1])
        np.testing.assert_allclose(z.ravel(), [0,4])

    def test_offset_direction(self):
        x = np.array([[1.], [-1.]])
        b = np.full(2, .5)
        result = correct(x, x, b, b, np.array([0]), np.array([1]))
        self.assertGreater(result[0], result[1])

    def test_nested_workflow(self):
        ids = pd.Index([f"{k:03}" for k in range(90)], name=ID)
        y = pd.DataFrame(dict(STUDYTYPE=2, PROGRESSDAY=np.arange(100,190),
                              PROGRESS=np.arange(90)%2), index=ids)
        h = pd.DataFrame(np.random.default_rng(8).normal(size=(90,12)), index=ids,
                         columns=CONTROL+SEQUENCE)
        h["episodes"] = np.arange(90)%3
        calls = []

        def predict(a,b):
            self.assertFalse(len(a.intersection(b)))
            calls.append((a,b))
            return pd.Series(np.linspace(0,1,len(b)), index=b)

        jobs = [("original",42,k,a,b) for k,(a,b) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=42).split(ids,y.PROGRESS),1)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with redirect_stdout(io.StringIO()):
                evaluate(y,h,jobs,predict,lambda train,q: h.loc[q,"sites"],{},out)
            self.assertEqual(len(calls),20)
            for k,(_,_,_,a,b) in enumerate(jobs):
                for fit,val in calls[4*k:4*k+3]:
                    self.assertEqual(set(fit.union(val)),set(ids[a]))
            self.assertEqual(len(reference(out/"oof.csv","sequence")),90)
            rows = pd.read_csv(out/"pairs.csv").query("group == 'all'")
            self.assertEqual(len(rows),5)
            self.assertTrue((rows.oracle >= rows.sequence).all())
            self.assertTrue((rows.probit == 0).all())
            refs = {"wide_day": reference(out/"oof.csv","core"),
                    "trio": reference(out/"oof.csv","history")}
            with redirect_stdout(io.StringIO()):
                evaluate(y,h,jobs,predict,lambda train,q: h.loc[q,"sites"],refs,out/"refs")
            frame = pd.read_csv(out/"refs"/"oof.csv")
            np.testing.assert_allclose(frame.core,frame.wide_day)
            np.testing.assert_allclose(frame.history,frame.trio)

    def test_overlap(self):
        y = pd.DataFrame(index=["a"])
        with self.assertRaises(ValueError):
            challenge(y, None, y.index, None, 42)

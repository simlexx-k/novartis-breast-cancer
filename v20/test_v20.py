import tempfile
import unittest
import hashlib
import os
import sys
from types import ModuleType
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .inference import COLUMNS, COMPACT, route, weighted_ranks
from .search import SEEDS, candidates, load_blocks, evaluate, select, scores_for, pairs
from .__main__ import run


class V20Tests(unittest.TestCase):
    def fixture(self, root):
        rng = np.random.default_rng(20)
        p = pd.DataFrame(dict(USUBJID=[f"p{i:03}" for i in range(50)], STUDYTYPE=2,
                              PROGRESS=np.arange(50)%2, PROGRESSDAY=110+10*np.arange(50)))
        oof = []
        for split, seeds in SEEDS.items():
            for seed in seeds:
                for k, (_, val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                    y = p.iloc[val]
                    frame = pd.DataFrame({c: pd.Series(rng.normal(size=len(y))).rank(pct=True) for c in COLUMNS})
                    frame["blend_30"] = .7*frame.reference+.3*frame.registry
                    oof.append(frame.assign(USUBJID=y.USUBJID.to_numpy(),split=split,seed=seed,fold=k))
        p.to_csv(root/"train.csv",index=False)
        pd.concat(oof).to_csv(root/"oof.csv",index=False)

    def test_fixture_validation_and_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            p, blocks = load_blocks(root/"oof.csv",root/"train.csv")
            self.assertEqual((len(p),len(blocks)),(50,30))
            cfgs = candidates("quick")
            b = blocks[0]
            np.testing.assert_array_equal(scores_for(b,cfgs)[:,12],
                                          weighted_ranks(b.frame,cfgs[12].weights))
            f = pd.read_csv(root/"oof.csv")
            f.loc[0,"USUBJID"] = f.loc[1,"USUBJID"]
            f.to_csv(root/"bad.csv",index=False)
            with self.assertRaises(ValueError):
                load_blocks(root/"bad.csv",root/"train.csv")

    def test_smoke_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            result = run("smoke",root/"oof.csv",root/"train.csv",None,root/"out",10)
            self.assertFalse(result["promote"])
            for name in ("search.csv","manifest.json","choice.json","paired.csv","selection_stability.csv"):
                self.assertTrue((root/"out"/name).exists())

    def test_route(self):
        study = pd.Series([2,1,2], index=["a","b","c"])
        ref = pd.Series([.2,.123456789012345,.8],index=["a","b","c"])
        x = pd.DataFrame({"registry":[.1,.9],COMPACT:[.4,.6]},index=["c","a"])
        risk = route(ref,x,study,{"registry":.5,COMPACT:.5})
        self.assertEqual(risk["b"],ref["b"])
        self.assertGreater(risk["a"],risk["c"])
        with self.assertRaises(ValueError):
            route(ref,x.iloc[:1],study,{"registry":1})
        with self.assertRaises(ValueError):
            route(ref,x,study,{"registry":1.1})

    def test_instrument(self):
        from .build import instrument
        source = "if True:\n    pred_map = pd.Series(pred, index=test[ID].values)\n"
        sha = hashlib.sha256(source.encode()).hexdigest()
        with patch("v20.build.REFERENCE_SHA",sha):
            patched = instrument(source)
            self.assertIn("v20_terms.csv",patched)
            self.assertIn(source.splitlines()[-1],patched)
            with self.assertRaises(ValueError):
                instrument(source+"# changed")
        compile(patched,"reference.py","exec")

    def test_notebook_routing_namespace_collision(self):
        """Execute generated cells in one namespace, as Kaggle does."""
        from .build import code, notebook

        def fake_book(parts):
            return {"cells": [{"cell_type":"code", "source":p} for p in parts]}

        stub = ModuleType("build_v18")
        stub.assemble = lambda title, parts: fake_book(parts)
        stub.book_b = lambda source, sha: fake_book(["""
from pathlib import Path
import pandas as pd
root = Path(".")
pd.DataFrame({"USUBJID":["001","002","003"],"prediction":[.123456789012345,.5,1.]}).to_csv("submission.csv",index=False)
pd.DataFrame({"USUBJID":["003","002"],"Compact_IPCW_P":[1.,.5]}).to_csv("v20_terms.csv",index=False)
"""])
        stub.book_a = lambda source: fake_book(["""
# Mimic the actual collision caused by inlining v17.py, plus helper globals.
def route(scores, study, registry, trial):
    raise AssertionError("Wrong V17 route")
def checked_weights(weights):
    raise AssertionError("Shadowed V20 helper")
def weighted_ranks(frame, weights):
    raise AssertionError("Shadowed V20 helper")
ID = "legacy_id"
COLUMNS = ()
module = None
def submit_a(root, module, output):
    pd.DataFrame({"USUBJID":["001","002","003"],"prediction":[.99,1.,.5]}).to_csv(output,index=False)
""", 'raise AssertionError("Excluded V18A final cell")'])
        source = "if True:\n    pred_map = pd.Series(pred, index=test[ID].values)\n"
        sha = hashlib.sha256(source.encode()).hexdigest()
        for weights, expected in [({"registry":.46, COMPACT:.54},[.73,.77,.123456789012345]),
                                  ({COMPACT:1.},[.5,1.,.123456789012345])]:
            with self.subTest(weights=weights), tempfile.TemporaryDirectory() as tmp:
                previous = Path.cwd()
                try:
                    os.chdir(tmp)
                    pd.DataFrame({"USUBJID":["003","001","002"],"STUDYTYPE":[2,1,2]}).to_csv("test.csv",index=False)
                    pd.DataFrame({"USUBJID":["002","003","001"],"prediction":0.}).to_csv("sample_submission.csv",index=False)
                    with patch.dict(sys.modules, {"build_v18":stub}), patch("v20.build.REFERENCE_SHA",sha):
                        cells = code(notebook(source,"",weights,{"Compact_IPCW_P":1.}))
                    env = {}
                    for number, cell in enumerate(cells):
                        exec(compile(cell,f"notebook-{number}","exec"),env)
                    saved = pd.read_csv("submission.csv",dtype={"USUBJID":str},converters={"prediction":float})
                    self.assertEqual(saved.USUBJID.tolist(),["002","003","001"])
                    self.assertEqual(saved.prediction.tolist(),expected)
                    self.assertFalse(Path("v20_terms.csv").exists())
                finally:
                    os.chdir(previous)

    def test_pairs_and_search(self):
        p = pd.DataFrame(dict(PROGRESSDAY=[120,120,150],PROGRESS=[1,0,1]))
        i,j = pairs(p)
        self.assertEqual(list(zip(i,j)),[(0,1),(0,2)])
        configs = candidates("full",{k.removeprefix("only_"):1/7 for k in COLUMNS if k.startswith("only_")})
        self.assertTrue(any(c.name=="omit_wide_day100" for c in configs))
        for c in configs:
            self.assertAlmostEqual(sum(c.weights.values()),1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            _, blocks = load_blocks(root/"oof.csv",root/"train.csv")
            result = evaluate(blocks[:2],configs[:3])
            self.assertEqual(len(result),6)
            self.assertIn(select(result,configs[:3]),configs[:3])


if __name__=="__main__":
    unittest.main()

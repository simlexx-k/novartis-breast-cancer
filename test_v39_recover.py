"""Regression tests for exactly the observed V39 hazard query-schema error."""
import ast
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd

import v39_recover as r
from v39 import __main__ as v39
from v24.replay import capture_path

STUB = """def hazard(F_tr, F_te, cols, idx1, idx2):
    Xte1 = F_te.iloc[idx1][cols].astype(float).values
    Xte2 = F_te.iloc[idx2][cols].astype(float).values
    return Xte1, Xte2
"""


class RecoveryTests(unittest.TestCase):
    def test_schema_alignment_and_missing_values(self):
        cols=["clinical",*r.ABSENT,"another"]
        tr=pd.DataFrame(np.ones((3,len(cols))),columns=cols)
        te=pd.DataFrame(dict(clinical=[1.,2.],another=[3.,4.],unused=[5.,6.]))
        original=te.copy(deep=True)
        env={};exec(STUB,env)
        with self.assertRaises(KeyError):
            env["hazard"](tr,te,cols,[0,1],[])
        env={};exec(r.align_worker(STUB),env)
        x,y=env["hazard"](tr,te,cols,[0,1],[])
        np.testing.assert_array_equal(x[:,0],[1.,2.])
        np.testing.assert_array_equal(x[:,-1],[3.,4.])
        self.assertTrue(np.isnan(x[:,1:-1]).all())
        self.assertEqual(y.shape,(0,len(cols)))
        pd.testing.assert_frame_equal(te,original)
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            env["hazard"](tr,te,cols+["unrelated_missing"],[0,1],[])
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            env["hazard"](tr,tr,cols,[0,1],[])
        with self.assertRaises(ValueError):
            r.align_worker(STUB.replace("Xte1","other"))
        with self.assertRaises(ValueError):
            r.align_worker(STUB+STUB)

    def test_exact_dispatch_and_kernel_unchanged(self):
        old=Mock()
        a=pd.Index(["a","b"]);v=pd.Index(["c"])
        b=r.Recovery(old,a,v,"worker",Path("cache"),"repair")
        with patch.object(r,"repaired_replay",return_value="repair") as worker:
            self.assertEqual(b.exact(a,v),"repair")
            worker.assert_called_once_with(old,a,v,"worker",Path("cache"),"repair")
            b.exact(v,a)
            old.exact.assert_called_once_with(v,a)
            b.kernel(a,v)
            old.kernel.assert_called_once_with(a,v)

    def test_original_core_recipe_is_identical(self):
        # Evaluate the actual source expression from the unchanged v39.run;
        # this catches drift between the two signature recipes without data.
        source=Path(v39.__file__).read_text()
        run=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="run")
        node=next(n for n in run.body if isinstance(n,ast.Assign)
                  and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="core")
        args=SimpleNamespace(root=Path("unused"))
        with patch.object(v39.prior,"train_hashes",return_value={"train":"data"}),\
             patch.object(v39,"versions",return_value={"python":"fixture"}),\
             patch.object(v39,"fold_source",return_value="fixture worker"),\
             patch.object(r,"fold_source",return_value="fixture worker"):
            env=dict(vars(v39),engine=r.base_engine(),args=args,reference={"prior":"receipt"},source="fixture")
            expected=eval(compile(ast.Expression(node.value),"<signature-test>","eval"),env)
            got=r.original_core(args,env["reference"],env["source"])
            self.assertEqual(got,expected)
            self.assertEqual(v39.prior.key_of(got),v39.prior.key_of(expected))

    def test_completed_cache_required_without_migration(self):
        a=pd.Index(["a","b"]);v=pd.Index(["c"])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);runner=SimpleNamespace(cache=root,signature="base")
            e=capture_path(root,"base",a,v,"exact")
            k=root/"kernel"/(v39.cache_key("base",a,v)+".csv")
            with self.assertRaisesRegex(ValueError,"refit"):
                r.require_existing(runner,a,v)
            for f in (e,k):
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_text("fixture")
                f.with_suffix(".receipt.json").write_text("fixture")
            r.require_existing(runner,a,v)
            self.assertEqual(e.read_text(),"fixture")
            self.assertEqual(k.read_text(),"fixture")


if __name__=="__main__": unittest.main()

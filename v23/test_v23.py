"""Synthetic checks only; actual checkpoint inference belongs to local/Kaggle run."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import features as engine
import numpy as np
import pandas as pd
from v22.test_v22 import full_fixture
from v21.test_v21 import cached
from v20.search import load_blocks

from .panel import ID,load,scheduled,wide_source
from .runtime import (context_ids,fit,route,take,pfn_predict,verify_bundle,SCORES,blend)
from .__main__ import cached_fit,evaluate,gate


class Tensor:
    def __init__(self,x):
        self.x=np.asarray(x)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.x


class Curve:
    def __init__(self,x): self.x=x
    def median(self): return Tensor(self.x)
    def rmst(self): return Tensor(self.x+10)


class FakePFN:
    def fit(self,X,T,delta):
        assert len(X)==len(T)==len(delta)
        assert np.all(T>0)
        self.n=X.shape[1]
        self.scale=np.nanmean(T)
        return self
    def predict_event_distribution(self,X):
        assert X.shape[1]==self.n
        x=np.nan_to_num(X,nan=0.)
        return Curve(np.abs(x[:,0])+self.scale+.001*x.sum(axis=1))


def fake_factory():
    return FakePFN(),lambda seed:None


def compact(base,tabs):
    return pd.DataFrame(dict(age=base.AGEGROUP,dx=-base.STAGEINITDAY,
                             grade=base.HISTGRAD,meta=base.META),index=base.index)


def wide():
    m=ModuleType("fake_wide");m.compact_features=compact
    return m


class V23Tests(unittest.TestCase):
    def test_schedule(self):
        t=pd.DataFrame({ID:["a"]*6,"DAY":[-2,2,28,28,80,98]})
        self.assertEqual(scheduled(t,"DAY").DAY.tolist(),[-2,28,28,80])

    def test_pinned_source_and_bundle_reject(self):
        with self.assertRaises(ValueError):
            wide_source("unreviewed")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                verify_bundle(Path(d))

    def test_features_and_target_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root)
            p,flags,views=load(engine,wide(),root,"train")
            for v in views.values():
                self.assertTrue(v.index.equals(p.index))
                self.assertFalse({ID,"STUDYTYPE","PROGRESS","PROGRESSDAY"}.intersection(v))
            self.assertFalse(any(x.startswith(("THERAPY","SCORE","ECG","QS")) for x in views["stable"]))
            path=root/"train/VS.csv"
            tab=pd.read_csv(path);tab.loc[0,"VSTESTDAY"]=100;tab.to_csv(path,index=False)
            with self.assertRaises(ValueError):
                load(engine,wide(),root,"train")

    def test_context_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root)
            p,_,_=load(engine,wide(),root,"train")
            a,b=context_ids(p,23041),context_ids(p,23073)
            self.assertTrue(a.equals(context_ids(p,23041)))
            self.assertFalse(a.equals(b))
            self.assertTrue(set(a).issubset(p.index))
            self.assertGreater(len(a),len(p)*.7)
            self.assertLess(len(a),len(p))
            self.assertEqual(p.loc[a].PROGRESS.nunique(),2)

    def test_fit_disjoint_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root)
            p,_,v=load(engine,wide(),root,"train")
            a,b=p.index[:90],p.index[90:]
            args=(fake_factory,take(v,a),p.loc[a],take(v,b))
            first,info=fit(*args);second,_=fit(*args)
            pd.testing.assert_frame_equal(first,second)
            self.assertEqual(tuple(first),SCORES)
            self.assertLess(info["context_0_patients"],len(a))
            self.assertTrue(first.index.equals(b))
            with self.assertRaises(ValueError):
                fit(fake_factory,take(v,a),p.loc[a],take(v,a))

    def test_cache_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root);p,_,v=load(engine,wide(),root,"train")
            a,b=p.index[:90],p.index[90:]
            cache=root/"cache"
            first,info,hit=cached_fit(fake_factory,v,p,a,b,cache,"test")
            self.assertFalse(hit)
            def fail(): raise AssertionError("Cache should not fit")
            second,info2,hit=cached_fit(fail,v,p,a,b,cache,"test")
            self.assertTrue(hit)
            self.assertEqual(info,info2)
            pd.testing.assert_frame_equal(first,second)
            _,_,hit=cached_fit(fake_factory,v,p,a,b,cache,"test",force=True)
            self.assertFalse(hit)
            _,_,hit=cached_fit(fake_factory,v,p,a,b,cache,"different")
            self.assertFalse(hit)

    def test_gate(self):
        summary=pd.DataFrame(dict(registry_reference=[.63,.63],proxy_compact=[.632,.633],
                                  proxy_primary=[.64,.641]),index=["original","repeat"])
        domain=pd.DataFrame(dict(ensemble=[.64]*6,compact=[.63]*6))
        paired=pd.DataFrame(dict(split=["original","repeat"]*2,
            baseline=["registry_reference"]*2+["proxy_compact"]*2,lower=[.002]*4))
        self.assertTrue(gate(summary,domain,paired,"full",30,2000,True)["promote"])
        self.assertFalse(gate(summary,domain,paired,"full",30,2000,False)["promote"])
        self.assertFalse(gate(summary,domain,paired,"quick",10,2000,True)["promote"])
        paired.loc[3,"lower"]=-.01
        self.assertFalse(gate(summary,domain,paired,"full",30,2000,True)["promote"])

    def test_quick_proxy_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=full_fixture(root,n=150)
            oof,choice=cached(root,raw)
            labels,blocks=load_blocks(oof,root/"train.csv")
            p,flags,views=load(engine,wide(),root,"train")
            dest=root/"out";dest.mkdir()
            result=evaluate(fake_factory,p,flags,views,blocks,json.loads(choice.read_text())["weights"],
                            dest,root/"cache","test","quick",0)
            self.assertFalse(result["promote"])
            self.assertTrue(result["checks"]["repeatability"])
            self.assertEqual(len(pd.read_csv(dest/"folds.csv")),10)
            d=pd.read_csv(dest/"domain_holdouts.csv")
            self.assertEqual(d.domain.nunique(),6)
            self.assertTrue((d.fit_n+d.target_n).eq(len(p)).all())
            # The synthetic therapy2 and monitoring masks coincide.
            self.assertEqual(len(list((root/"cache").glob("*.npz"))),14)
            self.assertEqual(int(d.cache_hit.sum()),2)

    def test_registry_route(self):
        base=pd.Series([.123456789012345,.51,.8,.91],index=list("abcd"))
        study=pd.Series([2,1,2,1],index=base.index)
        head=pd.Series([1.,0.],index=["b","d"])
        result=route(base,study,head)
        pd.testing.assert_series_equal(result.loc[study.eq(2)],base.loc[study.eq(2)])
        pd.testing.assert_series_equal(result.loc[study.eq(1)],blend(base.loc[study.eq(1)],head))

    def test_notebook_namespace(self):
        from .build import notebook,code
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root);q=full_fixture(root,"test",6)
            order=q[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            def book(parts):
                return {"cells":[{"cell_type":"code","source":part} for part in parts]}
            stub=ModuleType("build_v18")
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\ncheckpoint=root/'fake.pt'\n"
                +f"pd.DataFrame({{'USUBJID':{q[ID].tolist()!r},'prediction':[.11,.123456789012345,.6,.8,.91,1.]}}).to_csv('submission.csv',index=False)\n"
                +"def route(*args): raise ValueError('legacy symbol')\n"])
            with patch.dict("sys.modules",{"build_v18":stub}):
                cells=code(notebook("stub",Path(engine.__file__).read_text(),"stub"))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells):
                    exec(compile(c,f"cell-{k}","exec"),env)
                    if "v23_panel" in env:
                        env["v23_panel"].wide_module=lambda _:wide()
                    if "v23_runtime" in env:
                        env["v23_runtime"].make_factory=lambda _:fake_factory
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertEqual(out.loc["test001","prediction"],.123456789012345)
                self.assertEqual(out.loc["test003","prediction"],.8)
                self.assertEqual(out.loc["test005","prediction"],1.)
            finally:
                os.chdir(old)


if __name__=="__main__":
    unittest.main()

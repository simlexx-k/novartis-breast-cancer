"""Synthetic numerical, feature protection, cache, and notebook routing tests."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

import features as engine
from v21.test_v21 import cached
from v22.test_v22 import full_fixture
from v23 import panel as stable
from v20.search import load_blocks
from v24.test_v24 import frame
from v24.replay import capture_path

from . import model,panel
from .__main__ import cached_fit,domains,gate,evaluate,screen_references,validate_result
from v23.__main__ import key_of
from v20.search import digest


class V25Tests(unittest.TestCase):
    def setUp(self): self.limits=threadpool_limits(limits=1)
    def tearDown(self): self.limits.restore_original_limits()

    def test_risk_set_ties_and_gradient(self):
        t=np.array([1.,3.,3.,4.,1.,6.]);e=np.array([1,1,0,1,0,0])
        eta=np.array([.1,-.9,.3,.6,.2,-.3])
        risk=model.RiskSet(t,e,np.arange(len(t)))
        z,g=risk.loss_grad(eta,len(t))
        brute=np.mean([np.log(np.exp(eta[t>=t[i]]).sum())-eta[i]-np.log((t>=t[i]).sum()) for i in np.where(e)[0]])
        self.assertAlmostEqual(z,brute,places=12)
        self.assertLess(check_grad(lambda q:risk.loss_grad(q,len(t))[0],
            lambda q:risk.loss_grad(q,len(t))[1],eta),1e-6)
        rng=np.random.default_rng(12);n=120;t=rng.integers(1,22,size=n);e=rng.integers(0,2,size=n)
        a=rng.normal(size=(n,6));flags=pd.DataFrame({k:rng.random(n)>.5 for k in model.DOMAIN_NAMES})
        pooled,groups,_=model.environments(t,e,flags)
        self.assertEqual(len(groups),6)
        for robust in (False,True):
            args=(a,pooled,groups,robust)
            self.assertLess(check_grad(lambda b:model.objective(b,*args)[0],
                lambda b:model.objective(b,*args)[1],rng.normal(size=6)/5),1e-6)

    def test_source_only_representation(self):
        rng=np.random.default_rng(2)
        train=pd.DataFrame(dict(AGEGROUP=rng.integers(1,4,size=80),site_count=rng.integers(0,7,size=80),
            ECOG_last=rng.normal(size=80),weight_pct=rng.normal(size=80)),index=range(80))
        query=train.iloc[:3].set_axis([101,102,103]);query.loc[101,"AGEGROUP"]=999
        aa,bb,cols=model.representation(train,query)
        extended=pd.concat([query,pd.DataFrame({c:[10000.] for c in train},index=[200])])
        z,v,names=model.representation(train,extended)
        np.testing.assert_array_equal(aa,z);np.testing.assert_array_equal(bb,v[:3]);self.assertEqual(cols,names)
        self.assertTrue(np.isfinite(bb).all())
        self.assertTrue(any("×" in k for k in cols))
        with self.assertRaises(ValueError): model.representation(train,train)

    def test_fit_and_domain_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=150)
            p,flags,x=panel.load(engine,stable,root,"train")
            self.assertFalse(any(c.startswith(("THERAPY","QS","ECG","SCORE")) for c in x))
            self.assertFalse(set(engine.TARGETS)&set(x))
            a,v=p.index[:120],p.index[120:]
            pred,info=model.fit(x.loc[a],p.loc[a],flags.loc[a],x.loc[v])
            again,_=model.fit(x.loc[a],p.loc[a],flags.loc[a],x.loc[v])
            pd.testing.assert_frame_equal(pred,again)
            self.assertTrue(pred.index.equals(v))
            self.assertEqual(tuple(pred),model.SCORES)
            d=domains(p,flags,x,root/"cache","test")
            self.assertEqual(len(d),6)
            self.assertTrue((d.fit_n+d.target_n).eq(len(p)).all())
            self.assertTrue(d.environments.le(4).all())
            first,_,hit=cached_fit(x,p,flags,a,v,root/"cache","test")
            self.assertFalse(hit)
            with patch("v25.model.fit",side_effect=AssertionError("unexpected fit")):
                second,_,hit=cached_fit(x,p,flags,a,v,root/"cache","test")
                self.assertTrue(hit)
            pd.testing.assert_frame_equal(first,second)
            # Monitoring flags are constant on the excluded fit cohort.
            path=root/"train/VS.csv";t=pd.read_csv(path);t.loc[0,"VSTESTDAY"]=100;t.to_csv(path,index=False)
            with self.assertRaises(ValueError): panel.load(engine,stable,root,"train")

    def test_gate_and_provenance(self):
        s=pd.DataFrame(dict(trial_reference=[.63,.63],pooled_blend=[.631,.631],
                            v25_primary=[.634,.634]),index=["original","repeat"])
        d=pd.DataFrame(dict(gain=[.001]*6))
        b=pd.DataFrame(dict(split=["original","repeat"],baseline=["trial_reference"]*2,
                            lower=[.001,.002],draws=[2000,2000]))
        scr=gate(s,b,d,"screen",30,2000,True)
        self.assertTrue(scr["screen_ready"]);self.assertFalse(scr["promote"])
        self.assertTrue(gate(s,b,d,"full",30,2000,True)["promote"])
        self.assertFalse(gate(s,b,d,"full",2,2000,True)["promote"])
        b.loc[0,"lower"]=-.0001
        self.assertFalse(gate(s,b,d,"full",30,2000,True)["promote"])
        b.loc[0,"lower"]=.001
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp);core={"fake":True}
            (dest/"choice.json").write_text(json.dumps(scr))
            for name in ("summary.csv","paired.csv","domain_holdouts.csv","folds.csv","oof.csv"):
                (dest/name).write_text("fixture")
            hashes={p.name:digest(p) for p in dest.iterdir()}
            (dest/"manifest.json").write_text(json.dumps(dict(**core,signature=key_of(core),mode="screen",draws=2000,
                                                               result_hashes=hashes)))
            self.assertTrue(validate_result(dest,core,"screen")["screen_ready"])
            (dest/"oof.csv").write_text("changed")
            with self.assertRaises(ValueError): validate_result(dest,core,"screen")

    def test_screen_on_matched_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=full_fixture(root,n=150)
            oof,_=cached(root,raw);_,blocks=load_blocks(oof,root/"train.csv")
            p,flags,x=panel.load(engine,stable,root,"train")
            rows=[]
            for b in blocks:
                v=b.frame.index;a=p.index[~p.index.isin(v)]
                f=frame(v);path=capture_path(root/"v24cache","base",a,v,"screen");path.parent.mkdir(parents=True,exist_ok=True)
                f.to_csv(path,index_label=panel.ID)
                s,n,k=b.key;rows.append(f[["reference"]].rename(columns={"reference":"trial_reference"}).assign(split=s,seed=n,fold=k))
            refsdir=root/"prior";refsdir.mkdir()
            pd.concat(rows).to_csv(refsdir/"oof.csv",index_label=panel.ID)
            refs=screen_references(refsdir,root/"v24cache","base",p,blocks)
            self.assertEqual(len(refs),30)
            dest=root/"out";dest.mkdir()
            d=domains(p,flags,x,root/"cache","test")
            def reference(b,a,v): return refs[b.key]
            result=evaluate(p,flags,x,blocks,reference,d,dest,root/"cache","test","screen",0)
            self.assertEqual(result["folds"],30);self.assertFalse(result["promote"])
            self.assertEqual(len(pd.read_csv(dest/"folds.csv")),30)
            self.assertEqual(len(pd.read_csv(dest/"oof.csv")),900)

    def test_route_and_notebook_namespace(self):
        from .build import notebook,code
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root);q=full_fixture(root,"test",6)
            order=q[panel.ID].iloc[::-1].tolist()
            pd.DataFrame({panel.ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            base=pd.Series([.11,.123456789012345,.6,.8,.91,1.],index=q[panel.ID],name="prediction")
            def book(parts): return {"cells":[{"cell_type":"code","source":part} for part in parts]}
            stub=ModuleType("build_v18")
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\n"
                +f"pd.DataFrame({{'USUBJID':{base.index.tolist()!r},'prediction':{base.tolist()!r}}}).to_csv('submission.csv',index=False)\n"
                +"def route(*args): raise ValueError('legacy symbol')\n"])
            with patch.dict("sys.modules",{"build_v18":stub}),patch("v25.build.checked_source",lambda x:x):
                cells=code(notebook("stub",Path(engine.__file__).read_text()))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells): exec(compile(c,f"cell-{k}","exec"),env)
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(panel.ID)
                self.assertEqual(out.index.tolist(),order)
                reg=q.loc[q.STUDYTYPE.eq(2),panel.ID]
                np.testing.assert_array_equal(out.loc[reg,"prediction"],base.loc[reg])
            finally: os.chdir(old)


if __name__=="__main__": unittest.main()

"""Synthetic nested fitting, leakage guards, gates and self-contained notebook."""
import os
import json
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
from v20 import search
from v23 import panel as stable
from v24 import runtime as reader
from v24.test_v24 import frame
from v25 import panel
from v27.runtime import blend
from v27.test_v27 import fixture_records
from v22.test_v22 import full_fixture
from . import runtime as r, worker
from .__main__ import gate,domain_gate,normal,save,verify_stage,EXPECTED


class V30Tests(unittest.TestCase):
    def test_nested_split_and_gradient(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=180)
            y,_,x=panel.load(engine,stable,root,"train")
            a=y.index[:144];v=y.index[144:]
            inner=r.inner_splits(y.loc[a])
            self.assertEqual(len(inner),3)
            params=r.scaler(x.loc[a]);blocks=[];frames=[]
            for fit,query in inner:
                self.assertFalse(len(fit.intersection(query)))
                self.assertFalse(len(v.intersection(fit.union(query))))
                f=frame(query);frames.append(f)
                blocks.append(r.block(y.loc[query],f,x.loc[query],params))
            b=np.random.default_rng(30).normal(scale=.1,size=len(r.NAMES))
            err=check_grad(lambda b:r.objective(b,blocks)[0],lambda b:r.objective(b,blocks)[1],b)
            self.assertLess(err,1e-5)
            with threadpool_limits(limits=1):
                model=r.fit(y.loc[a],x.loc[a],frames)
            self.assertLessEqual(model["loss_after"],model["loss_before"]+1e-10)
            f=frame(v);sc=r.predict(f,x.loc[v],model)
            self.assertLessEqual(sc.residual.abs().max(),r.MAX_DELTA+1e-12)
            np.testing.assert_array_equal(sc.v27_primary,blend(f.reference,f.V1_Exact_C3))
            self.assertTrue(sc.v30_primary.between(0,1).all())
            with self.assertRaises(ValueError):r.fit(y.loc[a],x.loc[a],frames[::-1])
            # Outer labels aren't an input to predict.
            pd.testing.assert_frame_equal(sc,r.predict(f,x.loc[v],model))

    def test_nested_worker_excludes_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=120)
            y,_,_=panel.load(engine,stable,root,"train")
            eligible=y.index[:90];outer=y.index[90:]
            a,v=r.inner_splits(y.loc[eligible])[0]
            dest=root/"nested";dest.mkdir()
            worker.write_fold(engine,root,dest,a,v,eligible)
            tr=pd.read_csv(dest/"train.csv",dtype={r.ID:str})
            te=pd.read_csv(dest/"test.csv",dtype={r.ID:str})
            self.assertEqual(set(tr[r.ID]),set(a));self.assertEqual(set(te[r.ID]),set(v))
            self.assertTrue(te.STUDYTYPE.eq(1).all())
            self.assertFalse(set(te).intersection(engine.TARGETS))
            for name in (*engine.VISITS,*engine.HISTORY):
                for split,ids in (("train",a),("test",v)):
                    side=pd.read_csv(dest/split/f"{name}.csv",dtype={r.ID:str})
                    self.assertTrue(set(side[r.ID]).issubset(ids))
                    self.assertFalse(set(side[r.ID]).intersection(outer))
            with self.assertRaises(ValueError):worker.partition(a,v,y.index)
            with self.assertRaises(ValueError):worker.partition(a,a,eligible)

    def test_stage_gate(self):
        f=pd.DataFrame([dict(split=s,seed=n,fold=k,trial_reference=.64,
            v27_primary=.645,v30_primary=.648) for s,n,k in sorted(EXPECTED)])
        paired=pd.DataFrame([dict(split=s,baseline="v27_primary",gain=.003,lower=.001,
            upper=.004,wins=15,folds=15,draws=2000) for s in search.SEEDS])
        # Gate requires the separate transport stage before final promotion.
        d=gate(f,paired,"full")
        self.assertTrue(d["full_ready"]);self.assertFalse(d["promote"])
        paired.loc[0,"lower"]=-.001
        self.assertFalse(gate(f,paired,"full")["full_ready"])
        quick=f.loc[f.seed.isin([42,713])]
        self.assertTrue(gate(quick,None,"quick")["quick_ready"])
        dom=pd.DataFrame([dict(domain=f"{c}={i}",v27_primary=.6,v30_primary=.603)
            for c in panel.DOMAINS for i in (0,1)])
        self.assertTrue(domain_gate(dom)["promote"])
        dom.loc[0,"v30_primary"]=.59
        self.assertFalse(domain_gate(dom)["promote"])

    def test_smoke_cache_reconstruction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,_=fixture_records(root)
            y,flags,x=panel.load(engine,stable,root,"train")
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            core={"fixture":True}
            calls=[]
            def inner(y,label,allow_fit):
                calls.append((label,allow_fit))
                return [frame(v) for a,v in r.inner_splits(y)],{str(k):str(k) for k in range(1,4)}
            def unused(*args):raise AssertionError("Unexpected domain fit")
            state=y,flags,x,exact,core,inner,unused
            with threadpool_limits(limits=1):
                data=normal(y,x,exact,inner,"smoke",True,False)
            dest=root/"smoke";save(dest,core,"smoke",data)
            self.assertEqual(data[-1]["folds"],2)
            verify_stage(state,dest,"smoke")
            self.assertEqual([v for _,v in calls],[True,True,False,False])
            # Missing/corrupt cache hashes or report must block building.
            m=json.loads((dest/"manifest.json").read_text())
            m["nested_hashes"]={}
            (dest/"manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):verify_stage(state,dest,"smoke")

    def test_notebook_runs_nested_training_in_isolated_namespace(self):
        from .build import notebook
        from v27.build import code
        from v24.instrument import CAPTURE
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=150);q=full_fixture(root,"test",12)
            order=q[r.ID].iloc[::-1].tolist()
            pd.DataFrame({r.ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            ids=pd.Index(q.loc[q.STUDYTYPE.eq(1),r.ID],name=r.ID)
            terms=frame(ids)
            base=pd.Series(np.linspace(.11,.99,len(q)),index=q[r.ID],name="prediction")
            base.loc[ids]=terms.reference
            (root/"bundle"/"survivalpfn-inference").mkdir(parents=True)
            (root/"bundle"/"survivalpfn_v0.1.pt").write_bytes(b"fixture")
            # Synthetic inner reference writes a correctly reconstructed
            # capture; it deliberately uses no labels from the query table.
            fake_source=Path(reader.__file__).read_text()+"""
if __name__=="__main__":
    import pandas as pd
    import numpy as np
    q=pd.read_csv("test.csv",dtype={ID:str}).set_index(ID)
    assert "PROGRESS" not in q and "PROGRESSDAY" not in q
    rng=np.random.default_rng(24)
    f=pd.DataFrame({k:rank(rng.normal(size=len(q))) for k in FIELDS},index=q.index)
    f[DAY]=original_day(f);f["reference"]=combine(f)
    f.to_csv("v24_trial_terms.csv",index_label=ID)
    f.reference.rename("prediction").to_csv("submission.csv",index_label=ID)
"""
            def book(parts):return {"cells":[{"cell_type":"code","source":c} for c in parts]}
            stub=ModuleType("build_v18")
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\ncheckpoint=Path('bundle/survivalpfn_v0.1.pt')\n"
                +f"pd.DataFrame({{'USUBJID':{base.index.tolist()!r},'prediction':{base.tolist()!r}}}).to_csv('submission.csv',index=False)\n"
                +f"Path({CAPTURE!r}).write_text({terms.to_csv(index_label=r.ID)!r})\n"])
            with patch.dict("sys.modules",{"build_v18":stub}),patch("v27.build.capture_source",lambda s:s),patch("v30.build.fold_source",lambda s:fake_source):
                cells=code(notebook("stub",Path(engine.__file__).read_text()))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells):exec(compile(c,f"cell-{k}","exec"),env)
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(r.ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertFalse(Path(CAPTURE).exists())
                reg=q.loc[q.STUDYTYPE.eq(2),r.ID]
                np.testing.assert_array_equal(out.loc[reg,"prediction"],base.loc[reg])
                self.assertTrue(out.loc[ids,"prediction"].between(0,1).all())
                self.assertEqual(len(env["v30_frames"]),3)
            finally:os.chdir(old)


if __name__=="__main__":unittest.main()

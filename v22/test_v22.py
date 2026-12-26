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
from threadpoolctl import threadpool_limits

from v21.test_v21 import fixture,cached
from .panel import load,ID
from .model import (horizon_targets,censor_survival,design,standard,select_fit,domain_weights,
                    route,take,rank,blend)
from .__main__ import run,gate
from .audit import submission_audit


def full_fixture(root,split="train",n=120):
    p=fixture(root,split,n)
    p["AEACNRIB"]=0
    p["STAGEBSL"]=8
    # Give long follow-up and early/late events for all horizon tests.
    if split=="train":
        p["PROGRESSDAY"]=110+15*np.arange(n)
    for c in ("SAECOUNT","CTCCOUNT","MHCOUNT","CMCOUNT"):
        p[c]=np.arange(n)%3
    p.to_csv(root/f"{split}.csv",index=False)
    for key,(_,fields) in engine.VISITS.items():
        path=root/split/f"{key}.csv"
        x=pd.read_csv(path)
        for c in fields:
            if c not in x:
                x[c]=np.arange(len(x))%11
        x.to_csv(path,index=False)
    for key,(start,end,codes) in engine.HISTORY.items():
        path=root/split/f"{key}.csv"
        if not path.exists():
            x=pd.DataFrame({ID:p[ID].iloc[::2],start:-100})
            if end:
                x[end]=-25
            for col,values in codes.items():
                x[col]=list(values)[0]
            x.to_csv(path,index=False)
    return p


class V22Tests(unittest.TestCase):
    def setUp(self):
        self.limits=threadpool_limits(limits=1)
    def tearDown(self):
        self.limits.restore_original_limits()

    def test_ipcw_targets(self):
        t=np.array([100.,180.,180.,220.,400.])
        e=np.array([0,0,1,0,1])
        keep,y,w=horizon_targets(t,e,180)
        np.testing.assert_array_equal(keep,[False,False,True,True,True])
        np.testing.assert_array_equal(y,[1,0,0])
        np.testing.assert_allclose(w,[1.25,5/3,5/3])
        g=censor_survival(t,e)
        self.assertAlmostEqual(g(180,left=True),.8)
        self.assertAlmostEqual(g(180),.6)

    def test_design_training_only(self):
        a=pd.DataFrame({"AGEGROUP":[1]*5+[2]*5,"x":np.arange(10.)},index=range(10))
        b=pd.DataFrame({"AGEGROUP":[99,1],"x":[.5,100.]},index=[10,11])
        aa,bb=design(a,b)
        z=standard(aa,bb)[1]
        b.loc[11,"x"]=-1000.
        np.testing.assert_array_equal(z[0],standard(*design(a,b))[1][0])
        with self.assertRaises(ValueError):
            design(a,a)

    def test_feature_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root)
            p,flags,views=load(engine,root,"train")
            self.assertGreater(views["wide"].shape[1],views["compact"].shape[1])
            for f in views.values():
                self.assertTrue(f.index.equals(p.index))
                self.assertFalse({"PROGRESSDAY","PROGRESS","STUDYTYPE"}.intersection(f))
            path=root/"train/VS.csv"
            q=pd.read_csv(path);q.loc[0,"VSTESTDAY"]=100;q.to_csv(path,index=False)
            with self.assertRaises(ValueError):
                load(engine,root,"train")

    def test_nested_and_density(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root)
            p,flags,views=load(engine,root,"train")
            a,v=p.index[:90],p.index[90:]
            w,info=domain_weights(views["compact"].loc[a],views["compact"].loc[v],42)
            self.assertAlmostEqual(w.mean(),1.)
            self.assertGreater(info["ess"],len(a)*.5)
            args=(take(views,a),p.loc[a],flags.loc[a],take(views,v),42)
            ordinary,meta=select_fit(*args)
            adapted,meta2=select_fit(*args,density=w)
            self.assertEqual(meta,meta2)
            pd.testing.assert_frame_equal(ordinary,adapted[ordinary.columns])
            self.assertTrue(np.isfinite(adapted.to_numpy()).all())

    def test_routes(self):
        ref=pd.Series([.123456789012345,.5,.8,1.],index=list("abcd"))
        study=pd.Series([1,2,1,2],index=ref.index)
        new=pd.Series([1.,0.],index=["b","d"])
        r=route(ref,study,new)
        pd.testing.assert_series_equal(r.loc[study.eq(1)],ref.loc[study.eq(1)])
        pd.testing.assert_series_equal(r.loc[study.eq(2)],blend(ref.loc[study.eq(2)],new))

    def test_promotion(self):
        s=pd.DataFrame({"reference":[.63,.63],"v20":[.65,.65],"primary":[.653,.654]},index=["original","repeat"])
        d=pd.DataFrame({"selected":[.65]*6,"mixed":[.64]*6})
        b=pd.DataFrame({"split":["original","repeat"],"baseline":["v20"]*2,"lower":[.001,.001]})
        self.assertTrue(gate(s,d,b,"full",30,2000)["promote"])
        self.assertFalse(gate(s,d,b,"quick",10,2000)["promote"])
        self.assertFalse(gate(s,d,b,"full",30,0)["promote"])
        b.loc[1,"lower"]=-.01
        self.assertFalse(gate(s,d,b,"full",30,2000)["promote"])

    def test_smoke_and_submission_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=full_fixture(root);q=full_fixture(root,"test",6)
            ids=q[ID]
            a=pd.DataFrame({ID:ids,"prediction":np.linspace(.1,.9,6)})
            b=a.copy();b.loc[q.STUDYTYPE.eq(2),"prediction"]=[.5,.6,.7]
            a.to_csv(root/"a.csv",index=False);b.to_csv(root/"b.csv",index=False)
            oof,choice=cached(root,p)
            dest=root/"out"
            run("smoke",root,oof,choice,dest,0,False,root/"a.csv",root/"b.csv")
            self.assertFalse(json.loads((dest/"choice.json").read_text())["promote"])
            self.assertFalse((dest/"feature_shift.csv").exists())
            self.assertTrue((dest/"submission_parity.csv").exists())
            b.loc[0,"prediction"]=.99;b.to_csv(root/"b.csv",index=False)
            with self.assertRaises(ValueError):
                submission_audit(q.set_index(ID).STUDYTYPE,root/"a.csv",root/"b.csv",dest)

    def test_quick_true_proxy_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=full_fixture(root,n=150);full_fixture(root,"test",6)
            oof,choice=cached(root,p)
            dest=root/"out"
            run("quick",root,oof,choice,dest,0)
            d=pd.read_csv(dest/"domain_holdouts.csv")
            self.assertEqual(d.domain.nunique(),6)
            self.assertTrue((d.fit_n+d.target_n).eq(len(p)).all())
            self.assertTrue(np.isfinite(d[["mixed","selected","density_research","ess"]]).all().all())
            self.assertFalse(json.loads((dest/"choice.json").read_text())["promote"])

    def test_notebook_shared_namespace(self):
        from .build import notebook,code
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full_fixture(root);q=full_fixture(root,"test",6)
            order=q[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            def book(parts):
                return {"cells":[{"cell_type":"code","source":p} for p in parts]}
            stub=ModuleType("build_v18");stub.assemble=lambda title,parts:book(parts)
            def base(*args):
                return book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\n"
                    +f"v20_reference=pd.Series([.123456789012345,.5,.6,.8,1.,.9],index={q[ID].tolist()!r},name='prediction')\n"
                    +"v20_reference.to_csv('submission.csv',index_label='USUBJID')\n"
                    +"def route(*args): raise ValueError('unrelated legacy route')\n"])
            with patch.dict("sys.modules",{"build_v18":stub}),patch("v22.build.v20_notebook",base):
                cells=code(notebook("","",{}, {}, Path(engine.__file__).read_text()))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for i,c in enumerate(cells):
                    exec(compile(c,f"cell-{i}","exec"),env)
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertEqual(out.loc["test000","prediction"],.123456789012345)
                self.assertEqual(out.loc["test002","prediction"],.6)
                self.assertEqual(out.loc["test004","prediction"],1.)
            finally:
                os.chdir(old)


if __name__=="__main__":
    unittest.main()

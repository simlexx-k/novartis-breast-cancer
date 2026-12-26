import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from sklearn.model_selection import StratifiedKFold

from v20.inference import COLUMNS, COMPACT
from v20.search import SEEDS, REFERENCE_SHA, digest
from .panel import CATEGORIES,SITES,OBS,MED,ID,load_views
from .ranker import SCENARIOS, design_fit, fit_models, loss, pairs, route
from .__main__ import run, holdouts, fit_split


def fixture(root, split="train", n=80):
    root = Path(root)
    (root/split).mkdir(parents=True)
    rng = np.random.default_rng(21021 if split=="train" else 22022)
    k = np.arange(n)
    ids = [f"{split}{i:03}" for i in k]
    p = pd.DataFrame({ID:ids,"STUDYTYPE":2 if split=="train" else 1+k%2,
                      "STAGEINITDAY":-100-20*k})
    for c in CATEGORIES:
        p[c] = rng.integers(0,2,n)
    p["THERAPY2"] = k%2
    p["HISTGRAD"] = 1+k%3
    for c in SITES:
        p[c] = rng.integers(0,2,n)
    if split=="train":
        p["PROGRESS"] = k%5!=0
        p["PROGRESS"] = p.PROGRESS.astype(int)
        p["PROGRESSDAY"] = 110+10*k
    p.to_csv(root/f"{split}.csv",index=False)
    for name,(day,fields) in OBS.items():
        rows = []
        for i,pid in enumerate(ids):
            days = [0,28,84] if i%2 else [0]
            for d in days:
                rows.append({ID:pid,day:d,**{f:float(i+1)+rng.normal()+d/100 for f in fields}})
        pd.DataFrame(rows).to_csv(root/split/f"{name}.csv",index=False)
    for name in ("QS1","QS2"):
        pd.DataFrame({ID:ids[::3],"QSDAY":28}).to_csv(root/split/f"{name}.csv",index=False)
    rows = [{ID:pid,**dict(zip(MED,[-100-i,-60-i,1+i%3,1,1,4]))} for i,pid in enumerate(ids[::2])]
    pd.DataFrame(rows,columns=[ID,*MED]).to_csv(root/split/"PriorMED.csv",index=False)
    return p


def cached(root,p):
    rng = np.random.default_rng(21)
    frames = []
    for group,seeds in SEEDS.items():
        for seed in seeds:
            for k,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                f = pd.DataFrame({c:pd.Series(rng.normal(size=len(val))).rank(pct=True) for c in COLUMNS})
                f["blend_30"] = .7*f.reference+.3*f.registry
                frames.append(f.assign(**{ID:p.iloc[val][ID].to_numpy(),"split":group,"seed":seed,"fold":k}))
    oof,choice = root/"v19.csv",root/"choice.json"
    pd.concat(frames).to_csv(oof,index=False)
    choice.write_text(json.dumps(dict(protocol="exploratory_cached_oof_v20",reference_sha=REFERENCE_SHA,
        oof_sha256=digest(oof),train_sha256=digest(root/"train.csv"),weights={"registry":.46,COMPACT:.54})))
    return oof,choice


class V21Tests(unittest.TestCase):
    def test_features_and_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            p,proxy,audit,views=load_views(root)
            self.assertEqual(set(views),set(SCENARIOS))
            self.assertTrue(views["no_ecg"].filter(regex="^ECG_").isna().all().all())
            self.assertFalse({"PROGRESS","PROGRESSDAY"}.intersection(views["normal"]))
            self.assertTrue(views["normal"].index.equals(p.index))
            self.assertTrue(views["late_dropout"].filter(regex="^ECOG_").notna().any().any())
            self.assertEqual(len(list(holdouts(proxy))),6)
            for _,a,b in holdouts(proxy):
                self.assertEqual(len(a.intersection(b)),0)
                self.assertEqual(len(a)+len(b),len(p))
            # Reject a feature from after the prediction landmark.
            tab=pd.read_csv(root/"train/VS.csv")
            tab.loc[0,"VSTESTDAY"]=100
            tab.to_csv(root/"train/VS.csv",index=False)
            with self.assertRaises(ValueError):
                load_views(root)

    def test_gradients_and_pairs(self):
        rng=np.random.default_rng(1)
        blocks=[rng.normal(size=(30,4)),rng.normal(size=(31,4))]
        for robust in (False,True):
            err=check_grad(lambda b:loss(b,blocks,robust)[0],
                           lambda b:loss(b,blocks,robust)[1],np.zeros(4))
            self.assertLess(err,1e-6)
        y=pd.DataFrame(dict(PROGRESSDAY=[120,120,130],PROGRESS=[1,0,1]))
        i,j=pairs(y)
        self.assertEqual(list(zip(i,j)),[(0,1),(0,2)])

    def test_design_training_only(self):
        x=pd.DataFrame(dict(cat_code=[1]*6+[2]*6,numeric=np.arange(12.)),index=range(12))
        z=pd.DataFrame(dict(cat_code=[98,1],numeric=[100000.,np.nan]),index=[12,13])
        apply=design_fit(x)
        a=apply(z)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.allclose(a[0,:2],0))
        changed=z.copy()
        changed.loc[13,"numeric"]=-100000.
        np.testing.assert_array_equal(apply(changed)[0],a[0])

    def test_fit_shift_and_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root)
            p,proxy,_,views=load_views(root)
            _,a,b=next(holdouts(proxy))
            pred,info=fit_split(p,proxy,views,a,b,21017,cap=300)
            for f in pred.values():
                self.assertTrue(f.index.equals(b))
                self.assertTrue(np.isfinite(f.to_numpy()).all())
            self.assertGreaterEqual(len(info["groups"]),4)
            with self.assertRaises(ValueError):
                fit_split(p,proxy,views,a,a,21017)
            ref=pd.Series([.123456789012345,.5,1.],index=["a","b","c"])
            study=pd.Series([2,1,2],index=["b","a","c"])
            candidate=pd.Series([1.,0.],index=["b","c"])
            result=route(ref,candidate,study)
            self.assertEqual(result["a"],ref["a"])
            self.assertEqual(result["b"],.575)

    def test_smoke_cached_and_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=fixture(root); oof,choice=cached(root,p)
            run("smoke",root,oof,choice,root/"result",10)
            out=root/"result"
            for name in ("audit_summary.csv","stress_folds.csv","summary.csv","paired.csv","choice.json","manifest.json"):
                self.assertTrue((out/name).is_file())
            self.assertFalse(json.loads((out/"choice.json").read_text())["promote"])

    def test_quick_with_all_proxy_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=fixture(root); oof,choice=cached(root,p)
            out=root/"result"
            run("quick",root,oof,choice,out,0)
            domain=pd.read_csv(out/"domain_holdouts.csv")
            self.assertEqual(len(domain),24)
            self.assertEqual(domain.domain.nunique(),6)
            self.assertTrue((domain.fit_n+domain.target_n).eq(len(p)).all())
            self.assertTrue(domain.loc[domain.scenario.eq("normal"),"robust_rank_drift"].eq(0).all())
            self.assertFalse(json.loads((out/"choice.json").read_text())["promote"])

    def test_generated_notebook(self):
        from .build import notebook,code
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root); q=fixture(root,"test",6)
            order=q[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            stub=ModuleType("build_v18")
            def book(parts):
                return {"cells":[{"cell_type":"code","source":p} for p in parts]}
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda source,sha:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\n"
                +f"pd.DataFrame({{'USUBJID':{q[ID].tolist()!r},'prediction':[.123456789012345,.5,.6,.8,1.,.9]}}).to_csv('submission.csv',index=False)\n"])
            source="synthetic pinned reference"
            with patch.dict(sys.modules,{"build_v18":stub}),patch("v21.build.REFERENCE_SHA",hashlib.sha256(source.encode()).hexdigest()):
                cells=code(notebook(source))
            old=Path.cwd()
            try:
                os.chdir(root)
                env={}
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

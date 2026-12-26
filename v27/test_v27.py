"""Synthetic tests: fixed score, cache parity, exact-mode gate and notebook."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd
import features as engine

from v20 import search
from v21.test_v21 import cached
from v22.test_v22 import full_fixture
from v23 import __main__ as prior
from v24 import runtime as trial
from v24.instrument import CAPTURE
from v24.test_v24 import frame
from v26 import metrics
from .runtime import ID,HEAD,blend,route
from .__main__ import (PROTOCOL,SCREEN_HEAD,gate,evaluate,validate_result,audit_inputs,screen_candidate)


def fixture_records(root):
    raw=full_fixture(root,n=150);oof,_=cached(root,raw)
    p,blocks=search.load_blocks(oof,root/"train.csv")
    records=[]
    for b in blocks:
        f=frame(b.frame.index)
        # Synthetic scores only; no true reference or model fitting here.
        heads=pd.DataFrame({SCREEN_HEAD:f[HEAD],"C3_DiscreteHaz_screen_registry":f.C3_DiscreteHaz},index=f.index)
        records.append((b,{"trial_screen":(f.reference,heads,pd.DataFrame(index=f.index))}))
    return p,records,oof


def passing_folds(mode):
    records=[]
    for split,seeds in search.SEEDS.items():
        for n in seeds:
            if mode=="quick" and n not in (42,713): continue
            for k in range(1,6):
                records.append(dict(split=split,seed=n,fold=k,trial_reference=.64,probit=.66,v27_primary=.644))
    return pd.DataFrame(records)


class V27Tests(unittest.TestCase):
    def test_v26_overlay_and_registry(self):
        ids=pd.Index(list("abcdef"),name=ID)
        f=frame(ids[::2])
        base=pd.Series([f.reference.iloc[0],.123456789012345,f.reference.iloc[1],.7,f.reference.iloc[2],1.],index=ids,name="prediction")
        study=pd.Series([1,2,1,2,1,2],index=ids)
        np.testing.assert_array_equal(blend(f.reference,f[HEAD]),metrics.overlay(f.reference,f[HEAD]))
        out=route(base,study,f)
        pd.testing.assert_series_equal(out[study.eq(2)],base[study.eq(2)])
        np.testing.assert_array_equal(out[study.eq(1)],blend(f.reference,f[HEAD]))
        pd.testing.assert_series_equal(route(base,study*0+2,f.iloc[:0]),base)
        with self.assertRaises(ValueError): route(base,study,f.iloc[1:])

    def test_screen_exact_modes_and_gates(self):
        f=passing_folds("screen");s=f.groupby("split")[["trial_reference","probit","v27_primary"]].mean()
        b=pd.DataFrame(dict(split=["original","repeat"],baseline=["trial_reference"]*2,
                            lower=[.001,.002],draws=[2000,2000]))
        a=gate(s,f,b,"screen",2000)
        self.assertTrue(a["screen_ready"]);self.assertFalse(a["promote"])
        self.assertTrue(gate(s,f,b,"full",2000)["promote"])
        self.assertFalse(gate(s,f,b,"full",1000)["promote"])
        q=passing_folds("quick");qs=q.groupby("split")[list(s)].mean()
        self.assertTrue(gate(qs,q,None,"quick",0)["quick_ready"])
        self.assertFalse(gate(qs,q,None,"quick",0)["promote"])
        q.loc[q.split.eq("repeat"),"v27_primary"]=.6405
        qs=q.groupby("split")[list(s)].mean()
        self.assertFalse(gate(qs,q,None,"quick",0)["quick_ready"])
        b.loc[0,"lower"]=-.0001
        self.assertFalse(gate(s,f,b,"full",2000)["promote"])

    def test_screen_and_smoke_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,_=fixture_records(root)
            dest=root/"screen";dest.mkdir()
            out,hashes=evaluate(p,records,"screen",0,dest)
            self.assertEqual(out["folds"],30);self.assertFalse(out["promote"]);self.assertEqual(hashes,{})
            calls=[]
            def replay(b,a,v):
                self.assertFalse(len(a.intersection(v)))
                f=frame(v)
                f[HEAD]=trial.rank(-f[HEAD].to_numpy())
                f["reference"]=trial.combine(f)
                calls.append(b.key)
                return f,False,"hash"+"".join(map(str,b.key))
            dest=root/"smoke";dest.mkdir()
            out,hashes=evaluate(p,records,"smoke",0,dest,replayer=replay)
            self.assertEqual(len(calls),2);self.assertEqual(len(hashes),2)
            self.assertFalse(out["promote"])
            diff=pd.read_csv(dest/"exact_vs_screen.csv")
            self.assertFalse(diff.probit_equal.any())
            self.assertEqual(len(diff),2)

    def test_validate_quick_digests_and_recompute_gate(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            f=passing_folds("quick");s=f.groupby("split")[["trial_reference","probit","v27_primary"]].mean()
            decision=gate(s,f,None,"quick",0)
            f.to_csv(dest/"folds.csv",index=False);s.to_csv(dest/"summary.csv")
            (dest/"choice.json").write_text(json.dumps(decision))
            for name in ("oof.csv","margin_folds.csv","margin_summary.csv","exact_vs_screen.csv"):
                (dest/name).write_text("fixture")
            hashes={p.name:search.digest(p) for p in dest.iterdir()}
            core={"fixture":True}
            manifest=dict(**core,signature=prior.key_of(core),mode="quick",draws=0,
                          exact_capture_hashes={str(k):"fixture" for k in range(10)},result_hashes=hashes)
            (dest/"manifest.json").write_text(json.dumps(manifest))
            validate_result(dest,core,"quick")
            decision["quick_ready"]=False
            (dest/"choice.json").write_text(json.dumps(decision))
            manifest["result_hashes"]["choice.json"]=search.digest(dest/"choice.json")
            (dest/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): validate_result(dest,core,"quick")

    def test_audit_selected_signal_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,oof=fixture_records(root)
            dest=root/"audit";dest.mkdir()
            provenance={"v25_core":{"v24_signature":"fixture"}}
            (dest/"decision.json").write_text(json.dumps(dict(protocol="v26_cached_pair_error_audit_v1",
                folds=30,patients=len(p),new_model_fitted=False,promote=False,overlay_weight=.2)))
            pd.DataFrame([dict(route="trial_screen",stratum="all",candidate=SCREEN_HEAD,signal=True,
                               supported=True,seeds_positive=6,original=.0035,repeat=.0036)]).to_csv(dest/"opportunities.csv",index=False)
            pd.DataFrame([dict(route="trial_screen",method="overlay20",candidate=SCREEN_HEAD,
                               score_original=.65,score_repeat=.65,gain_original=.0035,gain_repeat=.0036,
                               wins_original=15,wins_repeat=15)]).to_csv(dest/"review.csv",index=False)
            for name in ("overall.csv","fold_pair_metrics.csv"): (dest/name).write_text("fixture")
            hashes={f.name:search.digest(f) for f in dest.glob("*.csv")}
            (dest/"manifest.json").write_text(json.dumps(dict(**provenance,result_hashes=hashes,
                decision_sha256=search.digest(dest/"decision.json"))))
            args=(engine,root,root/"stub",oof,root/"choice",root,root,root,root,root,dest)
            with patch("v27.__main__.v26.load_inputs",return_value=(p,None,records,provenance)),\
                 patch("v27.__main__.v24.versions",return_value={"fixture":True}):
                y,r,core,review=audit_inputs(*args)
                self.assertEqual(len(r),30);self.assertEqual(core["head"],HEAD)
                (dest/"review.csv").write_text("changed")
                with self.assertRaises(ValueError): audit_inputs(*args)

    def test_notebook_registry_parity(self):
        from .build import notebook,code
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root);q=full_fixture(root,"test",6)
            order=q[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            ids=pd.Index(q.loc[q.STUDYTYPE.eq(1),ID],name=ID)
            terms=frame(ids)
            base=pd.Series([.11,.123456789012345,.6,.8,.91,1.],index=q[ID],name="prediction")
            base.loc[ids]=terms.reference
            def book(parts): return {"cells":[{"cell_type":"code","source":part} for part in parts]}
            stub=ModuleType("build_v18")
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\n"
                +f"pd.DataFrame({{'USUBJID':{base.index.tolist()!r},'prediction':{base.tolist()!r}}}).to_csv('submission.csv',index=False)\n"
                +f"Path({CAPTURE!r}).write_text({terms.to_csv(index_label=ID)!r})\n"
                +"def route(*args): raise ValueError('legacy symbol')\n"])
            with patch.dict("sys.modules",{"build_v18":stub}),patch("v27.build.capture_source",lambda x:x):
                cells=code(notebook("stub"))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells): exec(compile(c,f"cell-{k}","exec"),env)
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertFalse(Path(CAPTURE).exists())
                reg=q.loc[q.STUDYTYPE.eq(2),ID]
                np.testing.assert_array_equal(out.loc[reg,"prediction"],base.loc[reg])
                np.testing.assert_array_equal(out.loc[ids,"prediction"],blend(terms.reference,terms[HEAD]))
            finally: os.chdir(old)


if __name__=="__main__": unittest.main()

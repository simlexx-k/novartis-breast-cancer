"""Synthetic score, fold, integrity, and notebook-routing tests (no private data)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd

from v20 import search
from v23 import __main__ as prior
from v24.instrument import CAPTURE
from v24.test_v24 import frame
from v26 import metrics
from v27.runtime import blend as v27_blend
from v27.test_v27 import fixture_records
from v22.test_v22 import full_fixture
from .runtime import ID, HAZARD, DK, WEIGHTS, blend, route
from .__main__ import COLUMNS, EXPECTED, FILES, gate, evaluate, scores, validate_result


def passing():
    f = pd.DataFrame([dict(split=s, seed=n, fold=k, pairs=200,
        trial_reference=.64, v27_primary=.645, hazard=.65, dk=.64, v28_primary=.647)
        for s,n,k in sorted(EXPECTED)])
    b = pd.DataFrame([dict(split=s, baseline="v27_primary", gain=.002, lower=.001,
        upper=.003, wins=15, folds=15, draws=2000) for s in search.SEEDS])
    return f,b


class V28Tests(unittest.TestCase):
    def test_fixed_score_and_route(self):
        ids = pd.Index(list("abcdef"), name=ID)
        a = pd.Series([.2,.8,.8,.6,.1,.4], index=ids)
        h = pd.Series([.6,.2,.3,.4,.7,.9], index=ids)
        d = pd.Series([.3,.9,.4,.5,.6,.7], index=ids)
        expected = (.9*a.rank(pct=True)+.05*h.rank(pct=True)+.05*d.rank(pct=True)).round(12)
        pd.testing.assert_series_equal(blend(a,h,d), expected)
        study = pd.Series([1,2,1,2,1,2], index=ids)
        q = study.index[study.eq(1)]
        t = pd.DataFrame({HAZARD:h.loc[q],DK:d.loc[q]})
        out = route(a,study,t)
        pd.testing.assert_series_equal(out.loc[q],blend(a.loc[q],h.loc[q],d.loc[q]))
        pd.testing.assert_series_equal(out[study.eq(2)],a[study.eq(2)])
        pd.testing.assert_series_equal(route(a,study*0+2,t.iloc[:0]),a)
        with self.assertRaises(ValueError): route(a,study,t.iloc[1:])
        with self.assertRaises(ValueError): blend(a,h.iloc[::-1],d)
        with self.assertRaises(ValueError): blend(a,h,d*10)
        with self.assertRaises(ValueError): blend(a,h,d.mask(d.eq(.5)))

    def test_gate_checks_incumbent_not_old_reference(self):
        f,b = passing()
        self.assertTrue(gate(f,b,2000)["promote"])
        b.loc[0,"lower"] = -.0001
        self.assertFalse(gate(f,b,2000)["promote"])
        f,b = passing()
        # Improved V18B but worse than V27: reject, despite the older baseline.
        f["v28_primary"] = .644
        b["gain"] = -.001
        b["wins"] = 0
        b["lower"] = -.002
        b["upper"] = 0
        self.assertFalse(gate(f,b,2000)["promote"])
        with self.assertRaises(ValueError): gate(f.iloc[:-1],b,2000)
        f,b = passing()
        b.loc[0,"gain"] = .01
        with self.assertRaises(ValueError): gate(f,b,2000)

    def test_exact_cache_evaluation_no_fit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,_=fixture_records(root)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            dest=root/"eval";dest.mkdir()
            result=evaluate(p,exact,0,dest)
            self.assertEqual(result["folds"],30)
            self.assertFalse(result["promote"])
            e=pd.read_csv(dest/"pair_errors.csv")
            np.testing.assert_allclose(e.gain,e.rescue-e.damage,atol=1e-14)
            self.assertEqual(len(pd.read_csv(dest/"oof.csv")),len(p)*6)
            self.assertEqual(set(e.window),{"all","near","other","early","late"})

    def test_verified_build_and_tamper_rejection(self):
        # Artificial pairs deliberately chosen to exercise a passing gate. Not
        # a model experiment or a claim that the real V28 will promote.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,_=fixture_records(root)
            exact=[]
            for b,_ in records:
                f=frame(b.frame.index);sc=scores(f)
                i,j=np.indices((len(f),len(f)))
                i,j=i.ravel(),j.ravel()
                c=metrics.credits(i,j,sc)
                keep=(c[:,1]==0)&(c[:,-1]==1)
                self.assertTrue(keep.any())
                b.i,b.j=i[keep],j[keep]
                b.early=np.ones(len(b.i),bool)
                exact.append((b,f))
            dest=root/"eval";dest.mkdir()
            def fake_boot(p,boot,names,draws):
                self.assertEqual(draws,2000)
                return pd.DataFrame([dict(split=s,baseline="v27_primary",gain=1.,
                    lower=.5,upper=1.,wins=15,folds=15,draws=draws) for s in search.SEEDS])
            with patch("v28.__main__.bootstrap",fake_boot):
                decision=evaluate(p,exact,2000,dest)
            self.assertTrue(decision["promote"])
            (dest/"choice.json").write_text(json.dumps(decision))
            core={"fixture":True}
            manifest=dict(**core,signature=prior.key_of(core),draws=2000,
                result_hashes={k:search.digest(dest/k) for k in FILES})
            (dest/"manifest.json").write_text(json.dumps(manifest))
            with patch("v28.__main__.bootstrap",fake_boot):
                validate_result(dest,core,p,exact)
                # Even a rehashed, plausible bootstrap result must reproduce.
                pair_path=dest/"paired.csv";original=pair_path.read_bytes()
                altered=pd.read_csv(pair_path);altered["lower"]=.4;altered.to_csv(pair_path,index=False)
                manifest["result_hashes"]["paired.csv"]=search.digest(pair_path)
                (dest/"manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): validate_result(dest,core,p,exact)
                pair_path.write_bytes(original);manifest["result_hashes"]["paired.csv"]=search.digest(pair_path)
                (dest/"manifest.json").write_text(json.dumps(manifest))
            # Change a score and even rewrite its hash: reconstruction must catch it.
            o=pd.read_csv(dest/"oof.csv");o.loc[0,"v28_primary"]=.012345
            o.to_csv(dest/"oof.csv",index=False)
            manifest["result_hashes"]["oof.csv"]=search.digest(dest/"oof.csv")
            (dest/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): validate_result(dest,core,p,exact)

    def test_notebook_executes_in_one_namespace(self):
        from .build import notebook
        from v27.build import code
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
                v27=v27_blend(terms.reference,terms.V1_Exact_C3)
                np.testing.assert_array_equal(out.loc[ids,"prediction"],blend(v27,terms[HAZARD],terms[DK]))
            finally: os.chdir(old)


if __name__ == "__main__":
    unittest.main()

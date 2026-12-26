"""Synthetic fixed-rule, provenance, control, and notebook tests."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v23 import __main__ as prior
from v24.instrument import CAPTURE
from v24.test_v24 import frame
from v26 import metrics
from v27.runtime import blend as v27_blend
from v27.test_v27 import fixture_records
from v22.test_v22 import full_fixture
from v28 import __main__ as v28
from .runtime import ID, HAZARD, DK, blend, route
from .__main__ import COLUMNS, EXPECTED, FILES, gate, evaluate, scores, validate_result, verify_v28


def finish(dest, decision, core, files, draws=2000):
    (dest/"choice.json").write_text(json.dumps(decision))
    manifest=dict(**core,signature=prior.key_of(core),draws=draws,
        result_hashes={k:search.digest(dest/k) for k in files})
    (dest/"manifest.json").write_text(json.dumps(manifest))
    return manifest


def passing():
    folds=pd.DataFrame([dict(split=s,seed=n,fold=k,pairs=100,
        trial_reference=.64,v27_primary=.645,hazard=.65,dk=.64,
        v28_primary=.646,dk_control=.6465,v29_primary=.647)
        for s,n,k in sorted(EXPECTED)])
    paired=pd.DataFrame([dict(split=s,baseline="v27_primary",gain=.002,lower=.001,
        upper=.003,wins=15,folds=15,draws=2000) for s in search.SEEDS])
    return folds,paired


class V29Tests(unittest.TestCase):
    def test_formula_and_controls(self):
        ids=pd.Index([f"p{i}" for i in range(30)],name=ID)
        f=frame(ids);s=scores(f)
        pd.testing.assert_frame_equal(s[list(v28.COLUMNS)],v28.scores(f))
        expected=(.9*s.v27_primary.rank(pct=True)+.1*f[HAZARD].rank(pct=True)).round(12)
        np.testing.assert_array_equal(s.v29_primary,expected)
        np.testing.assert_array_equal(s.dk_control,blend(s.v27_primary,f[DK]))
        study=pd.Series(1+np.arange(len(ids))%2,index=ids)
        q=study.index[study.eq(1)]
        x=route(s.v27_primary,study,f.loc[q])
        pd.testing.assert_series_equal(x[study.eq(2)],s.v27_primary[study.eq(2)])
        np.testing.assert_array_equal(x.loc[q],blend(s.v27_primary.loc[q],f.loc[q,HAZARD]))
        pd.testing.assert_series_equal(route(s.v27_primary,study*0+2,f.iloc[:0]),s.v27_primary)
        with self.assertRaises(ValueError):route(s.v27_primary,study,f)
        with self.assertRaises(ValueError):blend(s.v27_primary,f[HAZARD].iloc[::-1])
        with self.assertRaises(ValueError):blend(s.v27_primary,f[HAZARD]*10)

    def test_gate_unchanged_and_v28_guard(self):
        f,p=passing();self.assertTrue(gate(f,p,2000)["promote"])
        f["v28_primary"]=.648
        out=gate(f,p,2000)
        self.assertTrue(out["checks"]["material_gain"])
        self.assertFalse(out["checks"]["improvement_over_v28"])
        self.assertFalse(out["promote"])
        f,p=passing();p.loc[0,"lower"]=0
        self.assertFalse(gate(f,p,2000)["promote"])
        f,p=passing();f.loc[f.split.eq("repeat"),"v29_primary"]=.6458
        p.loc[p.split.eq("repeat"),"gain"]=.0008
        self.assertFalse(gate(f,p,2000)["promote"])
        with self.assertRaises(ValueError):gate(f.iloc[:-1],p,2000)

    def test_v28_unchanged_and_v29_real_bootstrap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,_=fixture_records(root)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            old=root/"old";old.mkdir()
            # Force a rejected V28 *fixture* using coherent fold gains and
            # nonpositive conditional bounds, irrespective of library versions.
            def negative_boot(p,boot,names,draws):
                rows=[]
                for s,group in boot.items():
                    for j,name in enumerate(names[:-1]):
                        ds=np.array([float(c[:,-1].mean()-c[:,j].mean()) for _,_,c in group])
                        rows.append(dict(split=s,baseline=name,gain=ds.mean(),lower=-1.,
                            upper=1.,wins=int((ds>0).sum()),folds=len(ds),draws=draws))
                return pd.DataFrame(rows)
            with patch("v28.__main__.bootstrap",negative_boot):
                r=v28.evaluate(p,exact,2000,old)
            self.assertFalse(r["promote"])
            core={"fixture":True}
            manifest=finish(old,r,core,v28.FILES)
            verify_v28(old,core,exact)
            old_hash=search.digest(old/"oof.csv")
            dest=root/"new";dest.mkdir()
            with threadpool_limits(limits=1):
                result=evaluate(p,exact,2000,dest)
            self.assertEqual(result["folds"],30)
            self.assertEqual(search.digest(old/"oof.csv"),old_hash)
            paired=pd.read_csv(dest/"paired.csv")
            self.assertEqual(len(paired),8)
            self.assertTrue(paired.draws.eq(2000).all())
            errors=pd.read_csv(dest/"pair_errors.csv")
            np.testing.assert_allclose(errors.gain,errors.rescue-errors.damage,atol=1e-14)
            self.assertEqual(set(errors.candidate),{"v28_primary","dk_control","v29_primary"})
            self.assertEqual(len(pd.read_csv(dest/"head_overlap.csv")),30)
            # A changed control OOF must fail even if its digest is rewritten.
            x=pd.read_csv(old/"oof.csv");x.loc[0,"v28_primary"]=.012345
            x.to_csv(old/"oof.csv",index=False)
            manifest["result_hashes"]["oof.csv"]=search.digest(old/"oof.csv")
            (old/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):verify_v28(old,core,exact)

    def test_passing_build_reconstruction_and_tamper(self):
        # Artificial pair directions used only to force a positive-gate fixture.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,records,_=fixture_records(root);exact=[]
            for b,_ in records:
                f=frame(b.frame.index);i,j=np.indices((len(f),len(f)))
                i,j=i.ravel(),j.ravel();c=metrics.credits(i,j,scores(f))
                keep=(c[:,1]==0)&(c[:,-1]==1)&(c[:,COLUMNS.index("v28_primary")]<1)
                self.assertTrue(keep.any())
                b.i,b.j=i[keep],j[keep];b.early=np.ones(len(b.i),bool)
                exact.append((b,f))
            dest=root/"eval";dest.mkdir()
            def fake_boot(p,boot,names,draws):
                rows=[]
                for s,group in boot.items():
                    for j,name in enumerate(names[:-1]):
                        ds=np.array([float(c[:,-1].mean()-c[:,j].mean()) for _,_,c in group])
                        rows.append(dict(split=s,baseline=name,gain=ds.mean(),
                            lower=.1,upper=1.,wins=int((ds>0).sum()),folds=len(ds),draws=draws))
                return pd.DataFrame(rows)
            with patch("v29.__main__.bootstrap",fake_boot):
                result=evaluate(p,exact,2000,dest)
                self.assertTrue(result["promote"])
                core={"fixture":True};manifest=finish(dest,result,core,FILES)
                validate_result(dest,core,p,exact)
                x=pd.read_csv(dest/"paired.csv");x.loc[0,"lower"]=.05
                x.to_csv(dest/"paired.csv",index=False)
                manifest["result_hashes"]["paired.csv"]=search.digest(dest/"paired.csv")
                (dest/"manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):validate_result(dest,core,p,exact)

    def test_generated_notebook_single_namespace(self):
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
                for k,c in enumerate(cells):exec(compile(c,f"cell-{k}","exec"),env)
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertFalse(Path(CAPTURE).exists())
                reg=q.loc[q.STUDYTYPE.eq(2),ID]
                np.testing.assert_array_equal(out.loc[reg,"prediction"],base.loc[reg])
                v27=v27_blend(terms.reference,terms.V1_Exact_C3)
                np.testing.assert_array_equal(out.loc[ids,"prediction"],blend(v27,terms[HAZARD]))
            finally:os.chdir(old)


if __name__=="__main__":unittest.main()

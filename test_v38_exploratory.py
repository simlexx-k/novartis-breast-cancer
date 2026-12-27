"""Synthetic tests for the standalone exploratory packaging and exact kernel."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import features as engine
import v38_exploratory as x
import v38_production as production
from probit_tuning import fit_kernel_arrays
from v20 import search
from v23 import __main__ as prior
from v24.instrument import CAPTURE
from v24.test_v24 import frame
from v27.runtime import blend as v27_blend
from v28.__main__ import EXPECTED
from v33.test_v33 import ClinicalStub
from v33.model import combine,RIDGE
from v35.test_v35 import synthetic_views,RawStub
from v36.model import prepare
from v22.test_v22 import full_fixture
from v38.runtime import blend,route

ID="USUBJID"


class V38ExploratoryTests(unittest.TestCase):
    def test_kernel_full_view_exact_parity(self):
        rng=np.random.default_rng(381)
        ids=pd.Index([str(k) for k in range(100)],name=ID)
        views=synthetic_views(ids)
        y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=rng.integers(100,1800,80),
                            PROGRESS=rng.integers(0,2,80)),index=ids[:80])
        q=ids[80:];ops=x.load_ops()
        with threadpool_limits(limits=1):
            a,b,_=prepare(ClinicalStub,views,y.index,q)
            raw=fit_kernel_arrays(a,y,np.vstack(list(b.values())),pd.RangeIndex(len(q)*len(b)),[RIDGE])[RIDGE]
            expected=combine(ClinicalStub,raw.iloc[:len(q)].set_axis(q))
            actual=production.head_from_views(ClinicalStub,ops,views,y,q)
            pd.testing.assert_series_equal(actual,expected)
            # V37 perturbations are query-only: corrupting source stress views
            # cannot change the full-view fitted kernel predictions.
            changed={k:v.copy() for k,v in views.items()}
            for k in list(changed)[1:]:
                changed[k].loc[y.index]=1e8
            pd.testing.assert_series_equal(production.head_from_views(ClinicalStub,ops,changed,y,q),actual)

    def test_production_cohorts_and_registry_only_skip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=80);te=full_fixture(root,"test",12)
            study=te.set_index(ID).STUDYTYPE
            ops=x.load_ops()
            head=production.load_head(RawStub,engine,ops,root,study)
            self.assertTrue(head.index.equals(study.index[study.eq(1)]))
            self.assertTrue(head.between(0,1).all())
            # Real Kaggle source returned an unnamed feature index. Metadata
            # normalization must preserve exact IDs, ordering and values.
            class Unnamed(RawStub):
                @staticmethod
                def build_features_v3(base,tabs):
                    return RawStub.build_features_v3(base,tabs).rename_axis(None)
            class SourceUnnamed(RawStub):
                @staticmethod
                def build_features_v3(base,tabs):
                    name=None if base.STUDYTYPE.eq(2).all() else ID
                    return RawStub.build_features_v3(base,tabs).rename_axis(name)
            class CombinedUnnamed(RawStub):
                @staticmethod
                def build_features_v3(base,tabs):
                    name=ID if base.STUDYTYPE.eq(2).all() else None
                    return RawStub.build_features_v3(base,tabs).rename_axis(name)
            # Some pandas releases keep the combined frame's unnamed index
            # after .loc[y.index], others adopt y.index.name. Exercise both
            # directions plus both unnamed; never ignore actual ID changes.
            for module in (Unnamed,SourceUnnamed,CombinedUnnamed):
                with self.subTest(module=module.__name__):
                    prepared=production.prepare_inputs(module,engine,ops,root,study)
                    pd.testing.assert_series_equal(production.head_from_views(module,ops,*prepared),head)
            class Reordered(RawStub):
                @staticmethod
                def build_features_v3(base,tabs):
                    return RawStub.build_features_v3(base,tabs).iloc[::-1].rename_axis(None)
            with self.assertRaises(ValueError):
                production.prepare_inputs(Reordered,engine,ops,root,study)
            # Registry query patients are excluded from any feature construction.
            changed=te.copy();changed.loc[changed.STUDYTYPE.eq(2),"AGEGROUP"]=1e6
            changed.to_csv(root/"test.csv",index=False)
            pd.testing.assert_series_equal(production.load_head(RawStub,engine,ops,root,study),head)
            with patch.object(engine,"read_table",side_effect=AssertionError("Read unnecessary data")):
                self.assertTrue(production.load_head(RawStub,engine,ops,root,study*0+2).empty)
            with self.assertRaises(ValueError):
                production.load_head(RawStub,engine,ops,root,study.iloc[::-1])
            class Leaky(RawStub):
                @staticmethod
                def build_features_v3(base,tabs):
                    return RawStub.build_features_v3(base,tabs)+len(base)
            with self.assertRaises(AssertionError):
                production.load_head(Leaky,engine,ops,root,study)

    def test_notebook_shared_namespace_actual_kernel(self):
        # Substitute the large reference and pinned feature extractor only;
        # execute all real assembly, capture/route checks and extracted kernels.
        import inspect
        from v27.build import code
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=80);te=full_fixture(root,"test",12)
            study=te.set_index(ID).STUDYTYPE
            order=te[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            ids=study.index[study.eq(1)];terms=frame(ids)
            base=pd.Series(np.linspace(.1,1,len(study)),index=study.index,name="prediction")
            base.loc[ids]=terms.reference
            def book(parts):
                for s in parts:compile(s,"cell","exec")
                return {"cells":[{"cell_type":"code","source":s} for s in parts]}
            stub=ModuleType("build_v18")
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\n"
                +f"pd.DataFrame({{'USUBJID':{base.index.tolist()!r},'prediction':{base.tolist()!r}}}).to_csv('submission.csv',index=False)\n"
                +f"Path({CAPTURE!r}).write_text({terms.to_csv(index_label=ID)!r})\n"
                +"def route(*args): raise ValueError('legacy symbol')\n"])
            # Match the production clinical module's top-level interface.
            clinical="import numpy as np\nimport pandas as pd\nfrom scipy.stats import norm\nfrom types import SimpleNamespace\ntorch=SimpleNamespace(set_num_threads=lambda n:None)\nimport features as engine\nfrom v35 import panel\n"
            clinical+=inspect.getsource(ClinicalStub)+"\n"+inspect.getsource(RawStub)+"\n"
            for name in ("select_usable_c3","prep_fit","prep_apply","probit_rank"):
                clinical+=f"{name}=RawStub.{name}\n"
            clinical+="def build_features_v3(base,tabs): return RawStub.build_features_v3(base,tabs).rename_axis(None)\n"
            expected_head=production.load_head(RawStub,engine,x.load_ops(),root,study)
            with patch.dict("sys.modules",{"build_v18":stub}),patch("v27.build.capture_source",lambda s:s):
                cells=code(x.notebook("stub",clinical,Path(engine.__file__).read_text()))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells):exec(compile(c,f"cell-{k}","exec"),env)
                out=pd.read_csv("submission.csv",dtype={ID:str},converters={"prediction":float}).set_index(ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertFalse(Path(CAPTURE).exists())
                reg=study.index[study.eq(2)]
                np.testing.assert_array_equal(out.loc[reg,"prediction"],base.loc[reg])
                expected=blend(v27_blend(terms.reference,terms.V1_Exact_C3),expected_head)
                np.testing.assert_array_equal(out.loc[ids,"prediction"],expected)
            finally:os.chdir(old)

    def test_audit_gate_and_receipt_hash(self):
        # Coherent synthetic summary for an all-positive audit. The real
        # bootstrap itself and score reconstruction are covered in other tests.
        a=x.audit
        data={k:.64 for k in a.COLUMNS}
        data.update(v27_primary=.645,v28_primary=.646,v29_primary=.646,v38_primary=.647)
        folds=pd.DataFrame([dict(zip(search.KEYS,k),pairs=100,**data) for k in sorted(EXPECTED)])
        pairs=pd.DataFrame([dict(split=s,model="selected",baseline=k,
                                  gain=data["v38_primary"]-data[k],
                                  lower=data["v38_primary"]-data[k]-.0005,
                                  upper=data["v38_primary"]-data[k]+.0005,
                                  wins=15,folds=15,draws=2000)
                             for s in search.SEEDS for k in a.BOOT[:-1]])
        decision=a.gate(folds,pairs,2000)
        self.assertTrue(decision["audit_ready"])
        core={"draws":2000}
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            for name in a.FILES:(dest/name).write_text("fixture\n")
            (dest/"choice.json").write_text(json.dumps(decision))
            pairs.to_csv(dest/"paired.csv",index=False)
            m=dict(**core,signature=prior.key_of(core),result_hashes={k:search.digest(dest/k) for k in a.FILES})
            (dest/"manifest.json").write_text(json.dumps(m))
            with patch.object(a,"check_cached_scores",return_value=(folds,{})),patch.object(x,"bootstrap",return_value=pairs):
                result,_=x.verify_audit(dest,core,None,[],{}, {})
                self.assertTrue(result["audit_ready"])
                self.assertFalse(result["promote"])
                # Rewritten digest cannot hide the altered conditional interval.
                altered=pairs.copy();altered.loc[0,"lower"]=-.01
                altered.to_csv(dest/"paired.csv",index=False)
                m["result_hashes"]["paired.csv"]=search.digest(dest/"paired.csv")
                (dest/"manifest.json").write_text(json.dumps(m))
                with self.assertRaises(AssertionError):x.verify_audit(dest,core,None,[],{}, {})

    def test_explicit_ack_and_metadata(self):
        with patch.object(x,"verify_inputs",side_effect=AssertionError("Read cache")):
            with self.assertRaisesRegex(ValueError,"acknowledge"):x.build(SimpleNamespace(acknowledge_exploratory=False))
        m=x.metadata("simonkosgei")
        self.assertEqual(m["id"],"simonkosgei/novartis-v38-exploratory")
        self.assertEqual(m["title"].lower().replace(" ","-"),x.KERNEL_SLUG)
        self.assertEqual(m["enable_internet"],"false")
        self.assertEqual(m["is_private"],"true")
        self.assertEqual(m["dataset_sources"],["leoprovorov/survivalpfn-v01-offline"])


if __name__=="__main__":unittest.main()

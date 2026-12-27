"""Synthetic no-private-data tests for the V39 locked submission package."""
import inspect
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
import v39_submission as x
from v39 import __main__ as base,model
from v39.test_v39 import cohort
from v24.instrument import CAPTURE
from v24.replay import capture_path
from v24.test_v24 import frame
from v27.runtime import blend as v27_blend
from v33.test_v33 import ClinicalStub
from v35.test_v35 import RawStub
from v22.test_v22 import full_fixture
from v38_production import load_head,head_from_views
from v27.build import code

ID=model.ID

class V39SubmissionTests(unittest.TestCase):
    def test_runtime_matches_frozen_blend_and_registry(self):
        env={};exec(x.runtime_source(),env)
        ids=pd.Index(['t0','r0','t1','r1'],name=ID)
        b=pd.Series([.7,.8,.1,.2],index=ids);study=pd.Series([1,2,1,2],index=ids)
        h=pd.Series([.2,.9],index=ids[::2]);out=env['route'](b,study,h)
        pd.testing.assert_series_equal(out.loc[h.index],model.blend(b.loc[h.index],h,.5))
        pd.testing.assert_series_equal(out.loc[ids[1::2]],b.loc[ids[1::2]])
        with self.assertRaises(ValueError):env['route'](b,study,h.rename(index={'t0':'r0'}))
        pd.testing.assert_series_equal(env['route'](b,study*0+2,h.iloc[:0]),b)
        pd.testing.assert_series_equal(env['blend'](b.iloc[:1],b.iloc[:1],.5),model.blend(b.iloc[:1],b.iloc[:1],.5))

    def test_production_kernel_exact_v39(self):
        p,_,views=cohort(100);a,v=p.index[:80],p.index[80:]
        with threadpool_limits(limits=1):
            expected,_=model.fit(ClinicalStub,views,p.loc[a],v)
            actual=head_from_views(ClinicalStub,x.previous.load_ops(),views,p.loc[a],v)
        pd.testing.assert_series_equal(actual,expected.full,check_names=False)

    def test_cached_replay_namespaces_and_tampering(self):
        p,_,views=cohort(100);a,v=p.index[:80],p.index[80:]
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            cache=Path(d);ns='repaired';meta=dict(worker_sha='worker',domain='surveys=0')
            runner=x.CachedReplay(cache,'original',[(a,v,ns,meta)])
            with self.assertRaisesRegex(ValueError,'no refit'):runner.exact(a,v)
            with self.assertRaisesRegex(ValueError,'no refit'):runner.kernel(a,v)
            path=capture_path(cache/'domain_recovery'/ns,ns,a,v,'exact');path.parent.mkdir(parents=True)
            frame(v).to_csv(path,index_label=ID)
            base.atomic_json(path.with_suffix('.receipt.json'),dict(signature=ns,sha256=base.search.digest(path),**meta))
            result,hit,h=runner.exact(a,v);self.assertTrue(hit);self.assertEqual(h,base.search.digest(path))
            pd.testing.assert_frame_equal(result,frame(v))
            original=capture_path(cache/'original','original',v,a,'exact');original.parent.mkdir(parents=True)
            frame(a).to_csv(original,index_label=ID)
            base.atomic_json(original.with_suffix('.receipt.json'),dict(signature='original',sha256=base.search.digest(original)))
            pd.testing.assert_frame_equal(runner.exact(v,a)[0],frame(a))
            z,info=model.fit(ClinicalStub,views,p.loc[a],v)
            k=cache/'original'/'kernel'/(base.cache_key('original',a,v)+'.csv');k.parent.mkdir()
            z.to_csv(k,index_label=ID)
            base.atomic_json(k.with_suffix('.receipt.json'),dict(signature='original',sha256=base.search.digest(k),info=info))
            with patch.object(model,'fit',side_effect=AssertionError('Unexpected fit')):
                pd.testing.assert_frame_equal(runner.kernel(a,v)[0],z)
            for f,call in ((path,runner.exact),(k,runner.kernel)):
                f.write_text(f.read_text()+'\n')
                with self.assertRaisesRegex(ValueError,'invalid'):call(a,v)

    def test_manifest_and_report_integrity(self):
        core={'worker_sha':'base'};first_core={'repair':'previous'};repair=x.repair_core(core,'worker')
        sig=base.prior.key_of(repair);original=base.prior.key_of(core)
        keys={'/'.join(map(str,k)) for k in base.expected('full')}|{'domain/'+k for k in base.DKEYS}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);saved=root/'saved';fresh=root/'fresh';saved.mkdir();fresh.mkdir()
            for name in base.FILES:
                if name=='choice.json':
                    (saved/name).write_text('{}');continue
                a=pd.DataFrame({'value':[.65]});b=a.copy()
                if name in ('folds.csv','domain_holdouts.csv'):
                    for k in ('exact_cache','kernel_cache'):a[k]=False;b[k]=True
                a.to_csv(saved/name,index=False);b.to_csv(fresh/name,index=False)
            m=dict(**repair,signature=sig,base_core=core,first_repair_core=first_core,mode='full',draws=2000,
                capture_hashes={k:{} for k in keys},capture_namespaces={'exact_default':original,
                'exact_overrides':{x.first.DOMAIN:x.second.FIRST_SIGNATURE,x.second.DOMAIN:sig},'kernel':original},
                result_hashes={k:base.search.digest(saved/k) for k in base.FILES})
            self.assertEqual(x.validate_manifest(saved,m,core,first_core,repair),sig)
            x.compare_reports(saved,fresh)
            (saved/'paired.csv').write_text('value\n0.9\n')
            with self.assertRaisesRegex(ValueError,'Changed'):x.validate_manifest(saved,m,core,first_core,repair)
            m['result_hashes']['paired.csv']=base.search.digest(saved/'paired.csv')
            with self.assertRaises(AssertionError):x.compare_reports(saved,fresh)
            m['capture_namespaces']['kernel']='wrong'
            with self.assertRaisesRegex(ValueError,'provenance'):x.validate_manifest(saved,m,core,first_core,repair)

    def test_recompute_actual_full_reports_from_receipts(self):
        p,flags,views=cohort(100)
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);cache=root/'cache';saved=root/'saved';fresh=root/'fresh';saved.mkdir();fresh.mkdir()
            runner=x.CachedReplay(cache,'original',[])
            all_jobs=[(a,v) for _,a,v in base.jobs(p,'full')]+[(a,v) for _,a,v in base.prior.holdouts(flags)]
            for a,v in all_jobs:
                path=capture_path(cache/'original','original',a,v,'exact');path.parent.mkdir(parents=True,exist_ok=True)
                frame(v).to_csv(path,index_label=ID)
                base.atomic_json(path.with_suffix('.receipt.json'),dict(signature='original',sha256=base.search.digest(path)))
                z,info=model.fit(ClinicalStub,views,p.loc[a],v)
                k=cache/'original'/'kernel'/(base.cache_key('original',a,v)+'.csv');k.parent.mkdir(parents=True,exist_ok=True)
                z.to_csv(k,index_label=ID)
                base.atomic_json(k.with_suffix('.receipt.json'),dict(signature='original',sha256=base.search.digest(k),info=info))
            for t in (saved,fresh):pd.DataFrame({'view':['full'],'rows':[100]}).to_csv(t/'view_audit.csv',index=False)
            with patch.object(model,'fit',side_effect=AssertionError('No fit in verifier')):
                first_decision,first_hashes=base.evaluate(p,flags,runner,'full',2000,saved)
                new_decision,new_hashes=base.evaluate(p,flags,runner,'full',2000,fresh)
            self.assertTrue(x.previous.same_decision(first_decision,new_decision))
            self.assertEqual(first_hashes,new_hashes)
            x.compare_reports(saved,fresh)

    def test_notebook_shared_namespace_actual_kernel(self):
        # Replace expensive reference and raw clinical extractor with fixtures;
        # execute assembled V27 capture/route and actual paired kernel code.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=80);te=full_fixture(root,'test',12)
            study=te.set_index(ID).STUDYTYPE;order=te[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,'prediction':0.}).to_csv(root/'sample_submission.csv',index=False)
            ids=study.index[study.eq(1)];terms=frame(ids)
            incumbent=pd.Series(np.linspace(.1,1,len(study)),index=study.index,name='prediction')
            incumbent.loc[ids]=terms.reference
            def book(parts):
                for s in parts:compile(s,'cell','exec')
                return {'cells':[{'cell_type':'code','source':s} for s in parts]}
            stub=ModuleType('build_v18');stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\n"
                +f"pd.DataFrame({{'USUBJID':{incumbent.index.tolist()!r},'prediction':{incumbent.tolist()!r}}}).to_csv('submission.csv',index=False)\n"
                +f"Path({CAPTURE!r}).write_text({terms.to_csv(index_label=ID)!r})\n"
                +"def route(*args): raise ValueError('legacy namespace')\n"])
            clinical="import numpy as np\nimport pandas as pd\nfrom scipy.stats import norm\nfrom types import SimpleNamespace\ntorch=SimpleNamespace(set_num_threads=lambda n:None)\nimport features as engine\nfrom v35 import panel\n"
            clinical+=inspect.getsource(ClinicalStub)+"\n"+inspect.getsource(RawStub)+"\n"
            for n in ('select_usable_c3','prep_fit','prep_apply','probit_rank'):clinical+=f'{n}=RawStub.{n}\n'
            clinical+="def build_features_v3(base,tabs): return RawStub.build_features_v3(base,tabs).rename_axis(None)\n"
            head=load_head(RawStub,engine,x.previous.load_ops(),root,study)
            with patch.dict('sys.modules',{'build_v18':stub}),patch('v27.build.capture_source',lambda s:s):
                cells=code(x.notebook('stub',clinical,Path(engine.__file__).read_text()))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells):exec(compile(c,f'cell-{k}','exec'),env)
                out=pd.read_csv('submission.csv',dtype={ID:str},converters={'prediction':float}).set_index(ID).prediction
                self.assertEqual(out.index.tolist(),order)
                self.assertFalse(Path(CAPTURE).exists())
                reg=study.index[study.eq(2)]
                np.testing.assert_array_equal(out.loc[reg],incumbent.loc[reg])
                np.testing.assert_array_equal(out.loc[ids],model.blend(v27_blend(terms.reference,terms.V1_Exact_C3),head,.5))
            finally:os.chdir(old)

    def test_ack_metadata_wrappers(self):
        with patch.object(x,'verify_inputs',side_effect=AssertionError('Audit read')):
            with self.assertRaisesRegex(ValueError,'acknowledge'):x.build(SimpleNamespace(acknowledge_exploratory=False))
        m=x.metadata('simonkosgei');self.assertEqual(m['id'],'simonkosgei/novartis-v39')
        self.assertEqual(m['code_file'],'novartis_v39.ipynb');self.assertEqual(m['enable_internet'],'false')
        self.assertEqual(m['enable_gpu'],'false');self.assertEqual(m['is_private'],'true')
        self.assertEqual(m['dataset_sources'],['leoprovorov/survivalpfn-v01-offline'])
        for name,h in x.WRAPPERS.items():self.assertEqual(base.search.digest(x.REPO/name),h)

if __name__=='__main__':unittest.main()

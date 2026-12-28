"""Synthetic unit and integration tests for censor-aware horizon boosting."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v48 import data
from v48.test_v48 import fixture
from v49 import metric
from v51 import model as v51
from . import features,model
from . import __main__ as run


class Tests(unittest.TestCase):
    def test_censoring_targets_and_monotone_integration(self):
        # Five events before 90, five censored before 90 and ten survivors.
        t=np.r_[np.arange(5)+1,np.arange(5)+20,np.arange(10)+1500].astype(float)
        e=np.r_[np.ones(5),np.zeros(5),np.ones(10)].astype(int)
        labels=model.targets(t,e)
        r=labels[0]
        self.assertEqual(r['h'],90.)
        self.assertEqual(r['cases'],5);self.assertEqual(r['controls'],10)
        self.assertFalse(r['known'][5:10].any())
        np.testing.assert_allclose(r['w'][:5],1.)
        np.testing.assert_allclose(r['w'][5:],1.5)
        np.testing.assert_allclose(model.pav([[.3,.1,.8,.6],[.1,.2,.3,.4]]),
                                   [[.2,.2,.7,.7],[.1,.2,.3,.4]])
        risk,curve=model.curves(np.array([[.2,.6,.4],[.7,.2,.8]]),[90,365,730])
        self.assertTrue((np.diff(curve,axis=1)>=0).all())
        self.assertTrue(((risk>=0)&(risk<=1)).all())
        np.testing.assert_allclose(curve[:,-1],curve[:,-2]) # constant unsupported tail

    def test_enrichment_and_source_only_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);c=features.enrich(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            self.assertFalse(any(x.endswith(':records') for x in c.numeric['history']))
            self.assertTrue(any(x.endswith(':slope30') for x in c.numeric['trajectory']))
            enc=features.Encoder().fit(c,a);s=enc.transform(c,a);q=enc.transform(c,b)
            self.assertTrue(any(x.endswith(':fraction') for x in s['full']))
            self.assertFalse(any(x.endswith(':records') for x in s['full']))
            for f in (*c.numeric.values(),*c.nominal.values()):f.loc[b,:]=999
            for records in c.history_codes.values():
                for i in b:records[i]={999.:100}
            enc2=features.Encoder().fit(c,a);s2=enc2.transform(c,a)
            for k in s:pd.testing.assert_frame_equal(s[k],s2[k],check_exact=True)
            q2=enc2.transform(c,b)
            self.assertEqual(list(q['full']),list(q2['full']))
            self.assertFalse(any('999' in col for col in q2['full']))
            self.assertTrue(any(not q[k].equals(q2[k]) for k in q))

    def test_shared_and_independent_curves(self):
        with threadpool_limits(limits=1):
            r=np.random.default_rng(52);x=r.normal(size=(140,5))
            t=r.uniform(5,1800,len(x));e=r.integers(0,2,len(x))
            x[:10,1]=np.nan
            labels=model.targets(t,e)
            for shared in (True,False):
                out=model.horizon_fit(x,x[:8],labels,(3,7),shared,1)
                self.assertEqual(set(out),{3,7})
                for risk,curve in out.values():
                    self.assertEqual(curve.shape,(8,len(model.HORIZONS)))
                    self.assertTrue((np.diff(curve,axis=1)>=-1e-12).all())
                    self.assertTrue(((risk>=0)&(risk<=1)).all())

    def test_outer_heldout_labels_and_control(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1),patch.object(model,'STAGES',(3,5,7)):
            root=Path(tmp);fixture(root);old=data.load_source(root);c=features.enrich(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            p,_,_,search,_,curve=model.fit_outer(c,a,b,42,old)
            source,query,_=metric.build(old,a,b)
            t,e=model.labels(old,a)
            reference,_=v51.global_control(source,query,t,e)
            np.testing.assert_array_equal(p['v50_global'],reference)
            c.patients.loc[b,'PROGRESS']=1-c.patients.loc[b,'PROGRESS']
            c.patients.loc[b,'PROGRESSDAY']+=1000
            after,_,_,search2,_,curve2=model.fit_outer(c,a,b,42,old)
            self.assertEqual(search,search2)
            self.assertEqual(len(search),len(model.NEW)*model.INNER_FOLDS*len(model.STAGES))
            for name in p:np.testing.assert_array_equal(p[name],after[name])
            for name in curve:np.testing.assert_array_equal(curve[name],curve2[name])

    def test_full_reporting_and_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1),patch.object(model,'STAGES',(2,3,5)):
            root=Path(tmp)/'raw';root.mkdir();fixture(root)
            dest=Path(tmp)/'full'
            decision=run.run(argparse.Namespace(root=root,dest=dest,mode='full',draws=20,benchmark=None,v48=None,v50=None))
            self.assertEqual(decision['folds'],30);self.assertEqual(decision['domain_holdouts'],6)
            self.assertTrue(decision['checks']['full_grid']);self.assertTrue(decision['checks']['nested_search'])
            self.assertFalse(decision['submission_ready']);self.assertFalse(decision['next_stage'])
            f=pd.read_csv(dest/'oof.csv')
            self.assertEqual(len(f),900);self.assertFalse(f.duplicated(['split','seed',data.ID]).any())
            columns=[f'{model.PRIMARY}_risk_{int(h)}' for h in model.HORIZONS]
            self.assertTrue((np.diff(f[columns].to_numpy(),axis=1)>=-1e-12).all())
            m=json.loads((dest/'manifest.json').read_text())
            self.assertNotIn('test.csv',m['source_files'])
            for name,digest in m['output_sha256'].items():self.assertEqual(run.sha(dest/name),digest)
            self.assertEqual(pd.read_csv(dest/'inner_search.csv').selected.sum(),36*len(model.NEW)*model.INNER_FOLDS)
            folds=pd.read_csv(dest/'folds.csv');holdouts=pd.read_csv(dest/'domain_holdouts.csv')
            prior=Path(tmp)/'v50';prior.mkdir()
            matched=folds.loc[folds.split.isin(run.MATCHED)]
            for frame,name in [(matched,'folds.csv'),(holdouts,'domain_holdouts.csv')]:
                frame.assign(rank_global=frame.v50_global).to_csv(prior/name,index=False)
            pm=dict(protocol='v50_independent_concordance_metric_v1',mode='full',seeds=run.MATCHED,
                    source_files=m['source_files'],output_sha256={k:run.sha(prior/k) for k in ('folds.csv','domain_holdouts.csv')})
            (prior/'manifest.json').write_text(json.dumps(pm))
            compared=run.compare_benchmark(prior,root,folds,holdouts,'v50')
            self.assertEqual(len(compared),26)
            np.testing.assert_allclose(compared.gain_over_v50_rank_global,compared[model.PRIMARY]-compared.v50_global)
            matched.assign(rank_global=.1).to_csv(prior/'folds.csv',index=False)
            with self.assertRaises(ValueError):run.compare_benchmark(prior,root,folds,holdouts,'v50')
            pm['output_sha256']['folds.csv']=run.sha(prior/'folds.csv')
            (prior/'manifest.json').write_text(json.dumps(pm))
            with self.assertRaisesRegex(ValueError,'does not reproduce'):run.compare_benchmark(prior,root,folds,holdouts,'v50')


if __name__=='__main__':unittest.main()

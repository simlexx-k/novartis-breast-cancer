"""Synthetic tests: exact component replay, gating, provenance and cache."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v48.test_v48 import fixture
from v48 import data
from v52 import features
from v53 import __main__ as audit
from . import model
from . import __main__ as v


def synthetic_fit(original,enriched,a,b,seed):
    """Orchestration fixture only: deliberately outcome-informed fake scores."""
    y=original.patients.loc[b,'PROGRESSDAY'].to_numpy()
    truth=audit.rank01(-y)
    rng=np.random.default_rng(seed)
    base=audit.rank01(truth+rng.normal(0,.22,len(b)))
    f=pd.DataFrame({model.BASE:base,model.JOINT:truth,model.HISTORY:truth},index=b)
    search=[]
    for name,settings,folds in [(model.JOINT,model.ranker.PENALTIES,model.ranker.INNER_FOLDS),
                                (model.HISTORY,model.horizon.STAGES,model.horizon.INNER_FOLDS)]:
        for k in range(1,folds+1):
            for setting in settings:
                search.append(dict(model=name,inner_fold=k,setting=setting,cindex=.5,
                                   fit_n=len(a)-20,target_n=20,selected=setting==settings[0]))
    return f,search,dict(l2=model.ranker.PENALTIES[0],stage=model.horizon.STAGES[0])


def prior_fixture(root,prior):
    c=data.load_source(root);p=c.patients
    rows=[]
    for name,a,b,seed in v.domain_jobs(c):
        f,*_=synthetic_fit(c,c,a,b,seed)
        i,j=audit.pairs(p.loc[b])
        scores=audit.credit(f.to_numpy(),i,j).mean(0)
        for k,head in enumerate(model.HEADS[1:],1):
            rows.append(dict(domain=name,model=head,baseline=scores[0],score=scores[k],gain=scores[k]-scores[0]))
    prior.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(prior/'domain_comparison.csv',index=False)
    choice=dict(protocol=audit.PROTOCOL,folds=30,domain_holdouts=6,diagnostic_only=True,fixed_blends=audit.FIXED)
    (prior/'choice.json').write_text(json.dumps(choice))
    m=dict(protocol=audit.PROTOCOL,source_files=v.fingerprints(root),seeds=audit.SEEDS,
           output_sha256={n:v.sha(prior/n) for n in ('choice.json','domain_comparison.csv')})
    (prior/'manifest.json').write_text(json.dumps(m))


class Tests(unittest.TestCase):
    def test_fixed_weights_and_rank_invariance(self):
        f=pd.DataFrame({model.BASE:[.1,.2,.4,.5],model.JOINT:[8.,2.,1.,3.],model.HISTORY:[.2,.1,.1,.9]})
        out=model.blend(f)
        expected=.8*audit.rank01(f[model.BASE])+.1*audit.rank01(f[model.JOINT])+.1*audit.rank01(f[model.HISTORY])
        np.testing.assert_array_equal(out[model.PRIMARY],expected)
        g=f.copy();g[model.JOINT]*=10
        np.testing.assert_array_equal(model.blend(g)[model.PRIMARY],expected)

    def test_real_replay_and_no_query_label_use(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1),patch.object(model.horizon,'STAGES',(3,5,7)):
            root=Path(tmp);fixture(root);c=data.load_source(root);enriched=features.enrich(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            f,search,info=model.fit_outer(c,enriched,a,b,42)
            reference,*_=model.ranker.fit_outer(c,a,b,42)
            history,*_=model.horizon.fit_outer(enriched,a,b,42,c)
            np.testing.assert_array_equal(f[model.BASE],reference['v50_global'])
            np.testing.assert_array_equal(f[model.JOINT],reference['joint_rank'])
            np.testing.assert_array_equal(f[model.HISTORY],history['history_shared'])
            v.validate_search(search,info,len(a))
            for cohort in (c,enriched):
                cohort.patients.loc[b,'PROGRESS']=1-cohort.patients.loc[b,'PROGRESS']
                cohort.patients.loc[b,'PROGRESSDAY']+=1000
            after,again,info2=model.fit_outer(c,enriched,a,b,42)
            pd.testing.assert_frame_equal(f,after,check_exact=True)
            self.assertEqual(search,again);self.assertEqual(info,info2)

    def test_grid_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            c=data.load_source(root)
            jobs=list(v.outer_jobs(c.patients))
            self.assertEqual(len(jobs),20)
            self.assertEqual(len(list(v.domain_jobs(c))),6)
            used={n for ns in audit.SEEDS.values() for n in ns}
            self.assertFalse(used.intersection(n for ns in v.SEEDS.values() for n in ns))
            keys=[f'{a}={b}' for a in data.AXES for b in (0,1)]
            domains=pd.DataFrame({'domain':keys,'gain':[.002]*6})
            self.assertTrue(v.domain_gate(domains)['domain_ready'])
            domains.loc[0,'gain']=-.004
            self.assertFalse(v.domain_gate(domains)['domain_ready'])
            folds=pd.DataFrame([dict(zip(v.KEYS,k),gain=.003) for k,*_ in jobs])
            paired=pd.DataFrame([dict(split=s,model=model.PRIMARY,gain=.003,wins=10,lower=.001,draws=2000) for s in v.SEEDS])
            self.assertTrue(v.full_gate(folds,paired,dict(domain_ready=True))['research_signal'])
            self.assertFalse(v.full_gate(folds,paired,dict(domain_ready=False))['research_signal'])
            paired.loc[0,'lower']=-.001
            self.assertFalse(v.full_gate(folds,paired,dict(domain_ready=True))['research_signal'])

    def test_full_staging_and_cache_integrity(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1),contextlib.redirect_stdout(io.StringIO()):
            t=Path(tmp);root=t/'raw';root.mkdir();fixture(root)
            prior=t/'v53';prior_fixture(root,prior)
            domain=t/'v54'/'domain';cache=t/'v54'/'cache';full=t/'v54'/'full'
            def args(mode,dest):
                return argparse.Namespace(root=root,v53=prior,domain=domain,cache=cache,dest=dest,mode=mode,draws=25)
            with patch.object(model,'fit_outer',side_effect=synthetic_fit) as fitted:
                result=v.run(args('domain',domain))
                self.assertTrue(result['domain_ready']);self.assertFalse(result['submission_ready'])
                self.assertEqual(fitted.call_count,6)
                v.run(args('domain',t/'v54'/'again'))
                self.assertEqual(fitted.call_count,6)
                self.assertTrue(pd.read_csv(t/'v54'/'again'/'domain_holdouts.csv').cache_hit.all())
                result=v.run(args('full',full))
                self.assertEqual(fitted.call_count,26)
                self.assertEqual(result['folds'],20)
                self.assertFalse(result['research_signal']) # 25 draws insufficient
                self.assertFalse(result['promote'])
                self.assertFalse(result['submission_ready'])
                pred=pd.read_csv(full/'oof.csv')
                self.assertEqual(len(pred),600)
                self.assertFalse(pred.duplicated(['split','seed',data.ID]).any())
                m=json.loads((full/'manifest.json').read_text())
                self.assertTrue(all(v.sha(full/k)==h for k,h in m['output_sha256'].items()))
                with self.assertRaises(FileExistsError):v.run(args('full',full))
                path=next(cache.glob('*/*/heads.csv'));path.write_text(path.read_text()+'\n')
                with self.assertRaisesRegex(ValueError,'Corrupt cache'):
                    # Run both stages to locate whichever cache was modified.
                    v.run(args('domain',t/'v54'/'bad_domain'))
                    v.run(args('full',t/'v54'/'bad_full'))
            f=domain/'choice.json';f.write_text(f.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'hash differs'):
                v.run(args('full',t/'v54'/'tampered'))

    def test_prior_tamper_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'raw';root.mkdir();fixture(root)
            prior=Path(tmp)/'v53';prior_fixture(root,prior)
            expected,_=v.verify_audit(prior,v.fingerprints(root))
            row=dict(domain='monitored=0',**expected['monitored=0'])
            v.verify_replay(row,expected['monitored=0'])
            row[model.JOINT]-=.01
            with self.assertRaisesRegex(ValueError,'discrepancy'):v.verify_replay(row,expected['monitored=0'])
            path=prior/'domain_comparison.csv';path.write_text(path.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):v.verify_audit(prior,v.fingerprints(root))


if __name__=='__main__':unittest.main()

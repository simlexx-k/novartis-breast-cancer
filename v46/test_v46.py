import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import features
from v20 import search
from v20.inference import MEMBERS, COMPACT
from v45 import __main__ as prior
from v46 import __main__ as v, instrument, replay


def fixture(n=240):
    rng=np.random.default_rng(46)
    p=pd.DataFrame(dict(STUDYTYPE=2,PROGRESS=np.arange(n)%2,PROGRESSDAY=110+3*np.arange(n)),index=pd.Index([f'p{i:04d}' for i in range(n)],name='USUBJID'))
    flags=pd.DataFrame({k:rng.random(n)>.5 for k in prior.AXES},index=p.index)
    return p,flags


class FakeRunner:
    def __init__(self,p): self.p=p;self.calls=[]
    def predict(self,a,b,seed,domain):
        assert not len(a.intersection(b)) and set(a).union(b)==set(self.p.index)
        self.calls.append((a,b,seed,domain))
        rng=np.random.default_rng(seed)
        f=pd.DataFrame({f'only_{k}':pd.Series(rng.normal(size=len(b)),index=b).rank(pct=True) for k in MEMBERS})
        f['reference']=sum(w*f[f'only_{k}'] for k,w in zip(MEMBERS,[.39,.20,.19,.10,.05,.03,.04])).rank(pct=True)
        f['registry']=pd.Series(rng.normal(size=len(b)),index=b).rank(pct=True)
        f['blend_30']=.7*f.reference+.3*f.registry
        return f,dict(reference_cache=False,registry_cache=False,reference_sha256='fake',registry_sha256='fake')


class V46Tests(unittest.TestCase):
    def test_optional_xgboost_metadata_does_not_block_replay(self):
        def version(name):
            if name=='xgboost':
                raise v.importlib.metadata.PackageNotFoundError(name)
            return '1.0'
        with patch.object(v.importlib.metadata,'version',side_effect=version):
            absent=v.dependency_versions()
        with patch.object(v.importlib.metadata,'version',return_value='1.0'):
            present=v.dependency_versions()
        self.assertIsNone(absent['xgboost'])
        self.assertEqual(present['xgboost'],'1.0')
        self.assertNotEqual(replay.key_of(absent),replay.key_of(present))
        with patch.object(v.importlib.metadata,'version',side_effect=v.importlib.metadata.PackageNotFoundError('numpy')):
            with self.assertRaisesRegex(RuntimeError,'required package metadata missing: numpy'):
                v.dependency_versions()

    def test_new_grid_and_domain_exclusion(self):
        p,flags=fixture()
        j=list(v.jobs(p,'full')); d=list(v.domains(p,flags))
        self.assertEqual((len(j),len(d)),(20,6))
        self.assertEqual({k for k,*_ in j},v.expected('full'))
        self.assertEqual(len(list(v.jobs(p,'smoke'))),2)
        self.assertEqual(len(list(v.jobs(p,'quick'))),10)
        for label,a,b,_ in d:
            axis,val=label.split('=');self.assertTrue(flags.loc[b,axis].eq(int(val)).all());self.assertTrue(flags.loc[a,axis].ne(int(val)).all())
        for seed in {k[1] for k,*_ in j}:
            allids=[i for k,a,b,_ in j if k[1]==seed for i in b]
            self.assertEqual(len(allids),len(set(allids)));self.assertEqual(set(allids),set(p.index))

    def test_isolated_write_and_query_labels(self):
        p,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'source';root.mkdir();(root/'train').mkdir()
            p.to_csv(root/'train.csv')
            for k in (*features.VISITS,*features.HISTORY):
                pd.DataFrame({'USUBJID':p.index,'feature':1}).to_csv(root/'train'/f'{k}.csv',index=False)
            folder=Path(tmp)/'worker';folder.mkdir()
            a,b=p.index[:180],p.index[180:]
            replay.write_fold(folder,root,a,b)
            train=pd.read_csv(folder/'train.csv');query=pd.read_csv(folder/'test.csv')
            self.assertTrue(train.STUDYTYPE.eq(2).all());self.assertTrue(query.STUDYTYPE.eq(2).all())
            self.assertTrue(set(features.TARGETS).issubset(train));self.assertFalse(set(features.TARGETS).intersection(query))
            self.assertEqual(set(query.USUBJID),set(b))
            for k in (*features.VISITS,*features.HISTORY):
                self.assertEqual(set(pd.read_csv(folder/'train'/f'{k}.csv').USUBJID),set(a))
                self.assertEqual(set(pd.read_csv(folder/'test'/f'{k}.csv').USUBJID),set(b))

    def test_refit_cache_and_reference_reconstruction(self):
        ids=pd.Index(['a','b','c'],name='USUBJID');weights=dict(zip(MEMBERS,[.39,.20,.19,.10,.05,.03,.04]))
        f=pd.DataFrame({k:[1/3,1.,2/3] for k in weights},index=ids);f['reference']=f[MEMBERS[0]]
        replay.check_terms(f,ids,weights)
        with tempfile.TemporaryDirectory() as tmp:
            cache=replay.Cache(Path(tmp),'signature');meta={'x':1}
            self.assertIsNone(cache.load('reference',meta,ids,f.columns))
            cache.save('reference',meta,f)
            pd.testing.assert_frame_equal(cache.load('reference',meta,ids,f.columns),f)
            path,receipt,_=cache.paths('reference',meta)
            path.write_text(path.read_text()+'\n')
            with self.assertRaises(ValueError):cache.load('reference',meta,ids,f.columns)
        f.loc['a','reference']=1.
        with self.assertRaises(ValueError): replay.check_terms(f,ids,weights)

    def test_resume_after_second_component_failure(self):
        p,_=fixture();a,b=p.index[:180],p.index[180:]
        weights=dict(zip(MEMBERS,[.39,.20,.19,.10,.05,.03,.04]))
        frame=pd.DataFrame({k:np.arange(1,len(b)+1)/len(b) for k in weights},index=b)
        frame['reference']=frame[MEMBERS[0]]
        calls=[]
        def fake_child(command,folder,log,env,marker):
            if marker.startswith('V46 reference'):
                calls.append('reference')
                frame[list(weights)].to_csv(folder/'v20_terms.csv',index_label='USUBJID')
                frame.reference.to_csv(folder/'submission.csv',header=['prediction'],index_label='USUBJID')
                log.write_text('V46 compact source-unsupported columns: []\n')
            else:
                calls.append('registry')
                if calls.count('registry')==1:raise RuntimeError('synthetic interruption')
                frame.reference.to_csv(folder/'registry.csv',header=['registry'],index_label='USUBJID')
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with patch.object(instrument,'worker',return_value='code'),patch.object(replay,'write_fold'),patch.object(replay,'run_child',side_effect=fake_child):
                runner=replay.Replayer(root,'pinned',weights,replay.Cache(root/'cache','sig'))
                with self.assertRaisesRegex(RuntimeError,'synthetic interruption'):runner.predict(a,b,42)
                scores,info=runner.predict(a,b,42)
                self.assertTrue(info['reference_cache']);self.assertFalse(info['registry_cache'])
                self.assertEqual(calls,['reference','registry','registry'])
                again,info=runner.predict(a,b,42)
                self.assertTrue(info['reference_cache'] and info['registry_cache'])
                pd.testing.assert_frame_equal(scores,again)

    def test_verify_frozen_screen_and_reject_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);screen=root/'screen';screen.mkdir();(root/'train').mkdir()
            source=root/'reference.py';oof=root/'oof.csv';v20=root/'v20.json';train=root/'train.csv'
            for path in (source,oof,v20,train,*(root/'train'/f'{k}.csv' for k in features.VISITS)):
                path.write_text('fixture')
            rows=[dict(split=s,seed=n,fold=k,v27_registry=.64,v45_primary=.65,v20=.66,v19_blend_30=.645)
                  for s,ns in search.SEEDS.items() for n in ns for k in range(1,6)]
            folds=pd.DataFrame(rows);summary=folds.groupby('split')[['v27_registry','v45_primary','v20','v19_blend_30']].mean()
            stable=folds.groupby(['split','seed'])[['v27_registry','v45_primary']].mean()
            strata=pd.DataFrame([dict(split=s,stratum=a+suffix,supported_folds=15,gain=.001)
                                for s in search.SEEDS for a in prior.AXES for suffix in ('=0','=1',':mixed')])
            paired=pd.DataFrame([dict(split=s,baseline='v27_registry',lower=.001,draws=2000) for s in search.SEEDS])
            decision=prior.gate(summary,stable,folds,paired,strata,2000)
            self.assertTrue(decision['screen_ready'])
            reports={'folds.csv':folds,'summary.csv':summary.reset_index(),'stability.csv':stable.reset_index(),
                     'paired.csv':paired,'domain_pair_folds.csv':strata,'domain_pair_summary.csv':strata}
            for name,f in reports.items():f.to_csv(screen/name,index=False)
            (screen/'choice.json').write_text(json.dumps(decision))
            (screen/'manifest.json').write_text(json.dumps(dict(protocol=prior.PROTOCOL,draws=2000,
                input_sha256={str(path):search.digest(path) for path in (source,oof,v20,train,*(root/'train'/f'{k}.csv' for k in features.VISITS))},
                output_sha256={name:search.digest(screen/name) for name in reports})))
            with patch.object(prior,'read_choice',return_value={'score':summary.v20.to_dict()}),patch.object(search,'reference_weights'):
                self.assertIn('v45_choice',v.verify_screen(root,oof,v20,source,screen))
                (screen/'summary.csv').write_text('changed')
                with self.assertRaisesRegex(ValueError,'integrity'):v.verify_screen(root,oof,v20,source,screen)

    def test_compact_adapter_and_reference_scope(self):
        compact=instrument.COMPACT_ORIGINAL+'\n\ndef our_heads():\n    F, FT = F[keep], FT.reindex(columns=keep)\n'+instrument.COMPACT_LOOP+'\n        pass\n'
        src='for fname, content in '+repr({'our_heads.py':compact})+'.items():\n    pass\n'
        src+='\nROOT = find_data_root()\n\ndef main():\n    n_tr, n_te1, n_te2 = len(train), len(idx1), len(idx2)\n'
        src+='    assert c_dh > 0.635, f"C3_DiscreteHaz check failed: {c_dh}"\n'
        src+='    Xte1 = F_te.iloc[idx1][cols].astype(float).values\n    dk_ms = dk.members()\n'
        src+='    pred_map = pd.Series(pred, index=test[ID].values)\n'
        with patch('v20.build.REFERENCE_SHA',hashlib.sha256(src.encode()).hexdigest()):
            for domain in (None,'surveys=0','surveys=1'):
                out=instrument.worker(src,domain);compile(out,'worker','exec')
                self.assertIn('requires actual registry routing',out)
                self.assertIn('our_members(keep)',out)
                self.assertEqual('V46 survey-free hazard query as NaN:' in out,domain=='surveys=0')
                self.assertEqual('V46 DK source-absent survey columns:' in out,domain=='surveys=1')
                self.assertIn('v20_terms.csv',out)
            with self.assertRaises(ValueError):instrument.worker(src+'# changed')
        # Exercise filtered constructor on exact reviewed member definition.
        def factory(*args,**kwargs):return (args,kwargs)
        ns=dict(CLIN=['x','missing'],CLIN_MEAS=['x','missing','v'],H7=[1],Bag=factory,Horizons=factory,Imputed=factory,PairLogit=factory)
        exec(instrument.COMPACT_ADAPTED,ns)
        m=ns['our_members'](['x','v'])
        self.assertEqual(m['hz_clin'][0][1],['x']);self.assertEqual(m['hz_meas'][0][1],['x','v']);self.assertEqual(m['pair'][0][1],['x'])
        with self.assertRaises(ValueError):ns['our_members'](['absent'])

    def test_full_synthetic_evaluation_and_modes(self):
        p,flags=fixture()
        for mode,n,domains in [('smoke',2,0),('quick',10,0),('full',20,6)]:
            runner=FakeRunner(p)
            reports,decision=v.evaluate(p,flags,runner,mode,10)
            self.assertEqual((len(runner.calls),decision['folds'],decision['domain_holdouts']),(n+domains,n,domains))
            self.assertFalse(decision['promote']);self.assertFalse(decision['submission_ready'])
            self.assertEqual(decision['checks']['full_grid'],mode=='full')
            self.assertEqual(len(reports['summary.csv']),2)
            if mode=='full':self.assertEqual(set(reports['domain_holdouts.csv'].domain),v.DOMAINS)

    def test_gate_pass_and_fail(self):
        rows=[dict(split=s,seed=n,fold=k,v27_registry=.64,v45_primary=.65,v20=.66,v19_blend_30=.645) for s,n,k in sorted(v.expected('full'))]
        f=pd.DataFrame(rows)
        summary=f.groupby('split')[['v27_registry','v45_primary','v20','v19_blend_30']].mean()
        stable=f.groupby(['split','seed'])[['v27_registry','v45_primary']].mean()
        strata=pd.DataFrame([dict(split=s,stratum=a+suffix,supported_folds=10,gain=.001) for s in v.SEEDS for a in prior.AXES for suffix in ('=0','=1',':mixed')])
        paired=pd.DataFrame([dict(split=s,baseline='v27_registry',lower=.001,draws=2000) for s in v.SEEDS])
        domains=pd.DataFrame([dict(domain=d,pairs=1000,v45_primary=.651,v27_registry=.64) for d in v.DOMAINS])
        result=v.gate(summary,stable,f,paired,strata,domains,'full',2000)
        self.assertTrue(result['submission_ready']);self.assertFalse(result['promote'])
        domains.loc[0,'v45_primary']=.63
        self.assertFalse(v.gate(summary,stable,f,paired,strata,domains,'full',2000)['submission_ready'])


if __name__=='__main__':unittest.main()

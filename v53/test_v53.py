"""Synthetic verification of cached-only complementarity audit."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v48.test_v48 import fixture
from . import __main__ as v


def make_reports(root, artifacts):
    fixture(root, n=150)
    cohort=v.data.load_source(root)
    p=cohort.patients
    jobs=v.grid(p)
    domains={f'{a}={b}':p.index[cohort.flags[a].eq(b)] for a in v.data.AXES for b in (0,1)}
    rng=np.random.default_rng(353)
    all_names=set(n for _,mapping in v.SPECS.values() for n in mapping.values())-set(v.REPLAYS)
    def frame(ids):
        f=pd.DataFrame({n:rng.normal(size=len(ids)) for n in sorted(all_names)},index=ids)
        # Exact same ranks, even though scale differs.
        f['v49_replay']=f.v49_adaptive*2+1
        f['v50_replay51']=f[v.BASE]*2
        f['v50_replay52']=f[v.BASE]+5
        return f
    folds={k:frame(b) for k,b in jobs.items()}
    ds={k:frame(b) for k,b in domains.items()}
    for version,(protocol,columns) in v.SPECS.items():
        path=artifacts/f'v{version}'/'full';path.mkdir(parents=True)
        seeds=v.MATCHED if version<=50 else v.SEEDS
        oof=[]; scores=[]; domain_scores=[]
        for key,b in jobs.items():
            if key[0] not in seeds:continue
            f=folds[key][list(columns.values())].rename(columns={a:b for b,a in columns.items()})
            i,j=v.pairs(p.loc[b])
            identity=dict(zip(v.KEYS,key))
            scores.append(dict(**identity,fit_n=len(p)-len(b),target_n=len(b),pairs=len(i),
                               **dict(zip(f.columns,v.credit(f.to_numpy(),i,j).mean(0)))))
            oof.append(f.reset_index().assign(**identity).sample(frac=1,random_state=8))
        for name,b in domains.items():
            f=ds[name][list(columns.values())].rename(columns={a:b for b,a in columns.items()})
            i,j=v.pairs(p.loc[b])
            domain_scores.append(dict(domain=name,fit_n=len(p)-len(b),target_n=len(b),pairs=len(i),
                                      **dict(zip(f.columns,v.credit(f.to_numpy(),i,j).mean(0)))))
        for name,f in [('oof.csv',pd.concat(oof,ignore_index=True)),('folds.csv',pd.DataFrame(scores)),('domain_holdouts.csv',pd.DataFrame(domain_scores))]:
            f.to_csv(path/name,index=False)
        m=dict(protocol=protocol,mode='full',seeds=seeds,
               source_files={k:v.sha(root/k) for k in v.required_sources(version)},
               output_sha256={k:v.sha(path/k) for k in ('oof.csv','folds.csv','domain_holdouts.csv')})
        (path/'manifest.json').write_text(json.dumps(m))
    return p,jobs,domains


def update_hash(path, name):
    file=path/'manifest.json';m=json.loads(file.read_text())
    m['output_sha256'][name]=v.sha(path/name)
    file.write_text(json.dumps(m))


class Tests(unittest.TestCase):
    def test_tied_credit_and_pair_rescue_damage(self):
        p=pd.DataFrame(dict(PROGRESSDAY=[100,100,120,130],PROGRESS=[1,0,1,0]))
        i,j=v.pairs(p)
        self.assertEqual(set(zip(i,j)),{(0,1),(0,2),(0,3),(2,3)})
        base=v.credit(np.array([2.,2.,3.,1.]),i,j)
        alt=v.credit(np.array([4.,2.,1.,3.]),i,j)
        r=v.decomposition(base,alt)
        self.assertAlmostEqual(r['gain'],r['rescue']-r['damage'])
        self.assertAlmostEqual(r['oracle_ceiling'],r['baseline']+r['rescue'])
        self.assertGreater(r['rescue'],0)
        self.assertGreater(r['damage'],0)
        np.testing.assert_array_equal(v.rank01([3,1,1,2]),[1,.375,.375,.75])
        np.testing.assert_array_equal(v.rank01([3,1,1,2]),v.rank01([13,11,11,12]))

    def test_full_reports_no_fits_or_promotion(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1),contextlib.redirect_stdout(io.StringIO()):
            temp=Path(tmp);root=temp/'raw';root.mkdir();art=temp/'artifacts';dest=art/'v53'/'audit'
            make_reports(root,art)
            decision=v.run(argparse.Namespace(root=root,artifacts=art,dest=dest,draws=25))
            self.assertEqual(decision['folds'],30)
            self.assertEqual(decision['domain_holdouts'],6)
            for name in ('promote','submission_ready','complementarity_signal','domain_pair_predictions_available'):
                self.assertFalse(decision[name])
            self.assertTrue(decision['no_fits'])
            s=pd.read_csv(dest/'summary.csv').set_index('split')
            self.assertTrue(s.loc[list(v.MATCHED),'blend_family_20'].notna().all())
            self.assertTrue(s.loc[list(v.ADDITIONAL),'blend_family_20'].isna().all())
            self.assertTrue(s.loc[list(v.ADDITIONAL),'v47_functional'].isna().all())
            self.assertTrue(s[v.PRIMARY].notna().all())
            d=pd.read_csv(dest/'domain_comparison.csv')
            self.assertFalse(d.model.str.startswith('blend').any())
            paired=pd.read_csv(dest/'paired.csv')
            for _,r in paired.iterrows():
                self.assertAlmostEqual(r.gain,s.loc[r.split,r.model]-s.loc[r.split,v.BASE])
            m=json.loads((dest/'manifest.json').read_text())
            self.assertTrue(all(v.sha(dest/k)==h for k,h in m['output_sha256'].items()))
            self.assertFalse(any('USUBJID' in pd.read_csv(f,nrows=0) for f in dest.glob('*.csv')))
            with self.assertRaises(FileExistsError):
                v.run(argparse.Namespace(root=root,artifacts=art,dest=dest,draws=25))

    def test_fingerprint_and_membership_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp);root=temp/'raw';root.mkdir();art=temp/'artifacts'
            p,jobs,domains=make_reports(root,art)
            path=art/'v52'/'full';f=v.read_csv(path/'oof.csv')
            f.loc[0,v.data.ID]='wrong-patient';f.to_csv(path/'oof.csv',index=False)
            hashes={k:v.sha(root/k) for k in v.required_sources(52)}
            def load():return v.load_version(52,path,root,p,jobs,domains,hashes)
            with self.assertRaisesRegex(ValueError,'fingerprint'): load()
            update_hash(path,'oof.csv')
            with self.assertRaisesRegex(ValueError,'membership'): load()
            f.loc[0,v.data.ID]=f.loc[1,v.data.ID];f.to_csv(path/'oof.csv',index=False)
            update_hash(path,'oof.csv')
            with self.assertRaisesRegex(ValueError,'patient keys'): load()

    def test_refit_disagreement_rejected(self):
        ids=pd.Index(['a','b','c','d'])
        key=('fresh_a',12511,1)
        captures={51:{key:pd.DataFrame({'v50_replay51':[1,2,3,4],'v51_joint':[2,1,3,4]},index=ids)},
                  52:{key:pd.DataFrame({'v50_replay52':[1,3,2,4],'v52_shared':[4,3,2,1]},index=ids)}}
        with self.assertRaisesRegex(ValueError,'Refit rank discrepancy'):
            v.combine(captures,{key:ids})

    def test_bootstrap_constant_difference(self):
        i=np.array([0,1,2]);j=np.array([1,2,0])
        c=np.array([[0.,.5],[0.,.5],[0.,.5]])
        result=v.bootstrap(3,{'fixture':[(i,j,c,[v.BASE,'candidate'])]},100).iloc[0]
        self.assertAlmostEqual(result.gain,.5)
        self.assertAlmostEqual(result.lower,.5)
        self.assertAlmostEqual(result.upper,.5)


if __name__=='__main__':
    unittest.main()

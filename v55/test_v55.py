"""Synthetic tests for outcome isolation, mass normalization and staged evaluation."""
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
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v48.test_v48 import fixture
from v52 import features
from v53 import __main__ as audit
from . import encoding,model
from . import __main__ as v


def make_benchmark(root,path):
    """Fabricated benchmark fixtures only, not clinical validation."""
    c=features.enrich(root);p=c.patients
    core={'source_files':v.raw_fingerprints(root),'seeds':v.SEEDS,
          'weights':{'v50_global':.8,'v51_joint':.1,'v52_shared':.1}}
    for mode,jobs,names in [('domain',list(v.domain_jobs(c)),('domain_oof.csv','domain_holdouts.csv')),
                             ('full',list(v.outer_jobs(p,'full')),('oof.csv','folds.csv'))]:
        dest=path/mode;dest.mkdir(parents=True)
        captures=[];rows=[]
        for key,a,b,seed in jobs:
            ident=dict(domain=key) if mode=='domain' else dict(zip(v.KEYS,key))
            rng=np.random.default_rng(seed)
            f=pd.DataFrame({n:rng.uniform(size=len(b)) for n in v.BENCH},index=b)
            i,j=audit.pairs(p.loc[b])
            rows.append(dict(**ident,fit_n=len(a),target_n=len(b),pairs=len(i),
                             **dict(zip(v.BENCH,audit.credit(f.to_numpy(),i,j).mean(0)))))
            captures.append(f.reset_index().assign(**ident))
        pd.concat(captures).to_csv(dest/names[0],index=False)
        pd.DataFrame(rows).to_csv(dest/names[1],index=False)
        m=dict(protocol='v54_independent_fixed_trio_transport_v1',mode=mode,core=core,signature=v.digest(core),
               output_sha256={n:v.sha(dest/n) for n in names},
               domain_manifest=v.sha(path/'domain'/'manifest.json') if mode=='full' else None)
        (dest/'manifest.json').write_text(json.dumps(m))


def synthetic_fit(c,fields,a,b,seed):
    """Mock orchestration only; scores are not outputs of a fitted model."""
    rng=np.random.default_rng(seed);pred={n:rng.normal(size=len(b)) for n in model.NAMES}
    search=[];report=[];info=[]
    e=c.patients.loc[a,'PROGRESS']
    sizes=[(k,len(aa),len(bb)) for k,(aa,bb) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(a,e),1)]
    for name in model.NAMES:
        for k,n,m in sizes:
            for l2 in model.PENALTIES:
                search.append(dict(model=name,inner_fold=k,l2=l2,fit_n=n,target_n=m,cindex=.5,
                                   converged=True,selected=l2==model.PENALTIES[0]))
        info.append(dict(model=name,l2=model.PENALTIES[0],converged=True))
    for k,n,m in [(0,len(a),len(b)),*sizes]:
        sizes2=[len(z) for z in np.array_split(np.arange(n),3)]
        for j,target in enumerate(sizes2,1):
            report.append(dict(inner_fold=k,phase='crossfit',encoding_fold=j,fit_n=n-target,target_n=target,
                               horizons=3,fields=2,mass_error=0.,raw=3,frequency=1,flat=2,hierarchical=2))
        report.append(dict(inner_fold=k,phase='outer_transform',encoding_fold=0,fit_n=n,target_n=m,
                           horizons=3,fields=2,mass_error=0.,raw=3,frequency=1,flat=2,hierarchical=2))
    return pred,search,report,info


class Tests(unittest.TestCase):
    def test_ipcw_known_status(self):
        t=np.r_[np.arange(5)+1,np.arange(5)+20,np.arange(10)+1500].astype(float)
        e=np.r_[np.ones(5),np.zeros(5),np.ones(10)].astype(int)
        w,y,support=encoding.ipcw_targets(t,e)
        self.assertEqual(support,list(encoding.HORIZONS))
        self.assertTrue((w[5:10]==0).all())
        self.assertTrue((y[:5]==1).all())
        self.assertTrue((y[10:]==0).all())
        self.assertAlmostEqual(w[:,0].sum(),15.)
        self.assertAlmostEqual(w[10,0]/w[0,0],1.5)

    def test_shrinkage_mass_and_unknown(self):
        ids=pd.Index([f'p{k}' for k in range(100)])
        query=pd.Index(['unknown','missing','known'])
        t=np.r_[np.arange(50)+1,np.arange(50)+1000.];e=np.ones(100,int)
        records={i:({'a':1,'b':100} if k<10 else {'c':1}) for k,i in enumerate(ids)}
        records.update(unknown={'new':1},known={'a':1})
        fields={'field':records}
        enc=encoding.Encoder().fit(fields,ids,t,e)
        self.assertLess(enc.report[0]['weighted_mass_error'],1e-10)
        self.assertEqual(enc.report[0]['levels'],3)
        x=enc.transform(fields,query)
        self.assertEqual(x['frequency'].loc['unknown','field'],0.)
        np.testing.assert_array_equal(x['flat'].loc['unknown'],np.zeros(3))
        np.testing.assert_array_equal(x['hierarchical'].loc['missing'],np.zeros(3))
        # All patients have a code, so the parent is the global rate.
        np.testing.assert_allclose(x['flat'],x['hierarchical'],atol=1e-12)
        with self.assertRaisesRegex(ValueError,'In-sample'):
            enc.transform(fields,ids[:1])

    def test_own_outcome_excluded_and_query_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);c=features.enrich(root)
            a,b=c.patients.index[:110],c.patients.index[110:]
            fields=encoding.code_fields(c)
            train,query,_=encoding.crossfit(c,fields,a,b,123)
            before,_,_=model.design(c,fields,a,b,123)
            ident=a[12]
            c.patients.loc[ident,'PROGRESS']=1-c.patients.loc[ident,'PROGRESS']
            c.patients.loc[ident,'PROGRESSDAY']+=1000
            after,_,_=encoding.crossfit(c,fields,a,b,123)
            for name in train:pd.testing.assert_series_equal(train[name].loc[ident],after[name].loc[ident],check_exact=True)
            design,_,_=model.design(c,fields,a,b,123)
            for name in model.NAMES:np.testing.assert_array_equal(before[name][0][12],design[name][0][12])
            _,before_query,_=encoding.crossfit(c,fields,a,b,123)
            c.patients.loc[b,'PROGRESS']=1-c.patients.loc[b,'PROGRESS']
            c.patients.loc[b,'PROGRESSDAY']+=2000
            again,q2,_=encoding.crossfit(c,fields,a,b,123)
            for name in after:
                pd.testing.assert_frame_equal(after[name],again[name],check_exact=True)
                pd.testing.assert_frame_equal(before_query[name],q2[name],check_exact=True)
            # Full nested model test below checks unchanged query predictions with query label changes.

    def test_real_nested_model_query_outcome_isolation(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1):
            root=Path(tmp);fixture(root);c=features.enrich(root)
            a,b=c.patients.index[:110],c.patients.index[110:];fields=encoding.code_fields(c)
            pred,search,report,info=model.fit_outer(c,fields,a,b,42)
            f=pd.DataFrame(pred,index=b);v.validate_capture(f,search,report,info,a,b)
            c.patients.loc[b,'PROGRESS']=1-c.patients.loc[b,'PROGRESS']
            c.patients.loc[b,'PROGRESSDAY']+=800
            second,s2,r2,i2=model.fit_outer(c,fields,a,b,42)
            self.assertEqual(search,s2);self.assertEqual(report,r2);self.assertEqual(info,i2)
            for n in model.NAMES:np.testing.assert_array_equal(pred[n],second[n])

    def test_staged_reports_cache_and_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=1),contextlib.redirect_stdout(io.StringIO()):
            t=Path(tmp);root=t/'raw';root.mkdir();fixture(root)
            bench=t/'v54';make_benchmark(root,bench)
            def args(mode):
                return argparse.Namespace(root=root,benchmark=bench,cache=t/'v55'/'cache',
                                          dest=t/'v55'/mode,mode=mode,draws=25)
            with patch.object(model,'fit_outer',side_effect=synthetic_fit) as fitted:
                self.assertEqual(v.run(args('smoke'))['folds'],2)
                self.assertEqual(v.run(args('screen'))['folds'],10)
                decision=v.run(args('full'));self.assertEqual(fitted.call_count,26)
                self.assertEqual(decision['folds'],20);self.assertEqual(decision['domain_holdouts'],6)
                self.assertFalse(decision['next_stage']);self.assertFalse(decision['submission_ready'])
                f=pd.read_csv(t/'v55'/'full'/'oof.csv')
                self.assertEqual(len(f),600)
                self.assertFalse(f.duplicated(['split','seed','USUBJID']).any())
                paired=pd.read_csv(t/'v55'/'full'/'paired.csv')
                self.assertEqual(set(paired.baseline),set(v.ALL)-{model.PRIMARY})
                m=json.loads((t/'v55'/'full'/'manifest.json').read_text())
                self.assertTrue(all(v.sha(t/'v55'/'full'/k)==h for k,h in m['output_sha256'].items()))
                with self.assertRaises(FileExistsError):v.run(args('full'))
                file=bench/'full'/'oof.csv';file.write_text(file.read_text()+'\n')
                c=features.enrich(root)
                with self.assertRaisesRegex(ValueError,'benchmark hash'):
                    v.read_benchmark(bench,c,v.raw_fingerprints(root))


if __name__=='__main__':unittest.main()

"""Regression tests for outcome-free support and cached diagnostic reporting."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import v40_audit as x
from v39 import __main__ as base,model
from v39.test_v39 import cohort,FakeExact
from v22.test_v22 import full_fixture

ID=x.ID

class V40Tests(unittest.TestCase):
    def test_distance_source_only_and_missing(self):
        a=pd.DataFrame({'code':[1.,2.,np.nan],'value':[0.,10.,np.nan]},index=['a','b','c'])
        b=pd.DataFrame({'code':[1.,np.nan,3.],'value':[0.,np.nan,100.]},index=['d','e','f'])
        aa,ba=x.mixed_distance(a,b,('code',),('value',))
        np.testing.assert_array_equal(np.diag(aa),0.)
        np.testing.assert_array_equal(ba[0],aa[0]);np.testing.assert_array_equal(ba[1],aa[-1])
        np.testing.assert_array_equal(ba[2],1.)
        # Categorical magnitude and query extremity cannot set source scale.
        a2=a.copy();b2=b.copy();a2['code']=a2.code*100;b2['code']=b2.code*100
        b2.loc['f','value']=10000
        np.testing.assert_array_equal(x.mixed_distance(a2,b2,('code',),('value',))[0],aa)
        np.testing.assert_array_equal(x.mixed_distance(a2,b2,('code',),('value',))[1],ba)
        with self.assertRaises(ValueError):x.mixed_distance(a,a,('code',),('value',))

    def test_support_excludes_self_and_query_invariance(self):
        a=pd.DataFrame({'value':np.arange(30.)},index=[f'a{i}' for i in range(30)])
        b=pd.DataFrame({'value':[15.,1000.]},index=['q1','q2'])
        d,out,info=x.support(a,b,(),('value',))
        self.assertGreater(info['source_mean'],0.)
        self.assertFalse(out.iloc[0]);self.assertTrue(out.iloc[1])
        b2=pd.concat([b,pd.DataFrame({'value':[1e12]},index=['q3'])])
        d2,o2,r2=x.support(a,b2,(),('value',))
        pd.testing.assert_series_equal(d,d2.loc[b.index]);pd.testing.assert_series_equal(out,o2.loc[b.index])
        self.assertEqual(info['threshold'],r2['threshold'])
        with self.assertRaises(ValueError):x.support(a.iloc[:10],b,(),('value',))

    def test_pair_partition_and_gain(self):
        n=40;ids=pd.Index([f'p{i}' for i in range(n)],name=ID)
        p=pd.DataFrame({'PROGRESS':1,'PROGRESSDAY':100+np.arange(n)*10},index=ids)
        flags=pd.DataFrame({'test_flag':np.arange(n)%2},index=ids)
        b=pd.Series(np.linspace(1,0,n),index=ids);h=b.iloc[::-1].set_axis(ids)
        z=model.scores(b,b,h);o=pd.Series(np.arange(n)%3==0,index=ids)
        rows,d=x.pair_rows(p,flags,z,{'clinical':o,'recording':~o},dict(scope='outer',split='fixture',seed=1,fold=1))
        f=pd.DataFrame(rows);f=f[f.candidate.eq('v39_primary')];allrow=f[f.stratum.eq('all')].iloc[0]
        for name in ('component:','support:clinical:','support:recording:','time:','margin:'):
            a=f[f.stratum.str.startswith(name)]
            self.assertEqual(a.pairs.sum(),allrow.pairs)
            self.assertAlmostEqual(float((a.gain*a.pairs).sum()/a.pairs.sum()),allrow.gain)
        np.testing.assert_allclose(f.gain,f.rescue-f.damage,atol=1e-12)
        self.assertEqual(d['component_pair_disagreement'],1.)
        summary=x.summarize(pd.DataFrame(rows));self.assertTrue(summary.supported_folds.le(summary.folds_present).all())
        self.assertTrue(summary.loc[summary.supported_folds.eq(0),'gain'].isna().all())

    def test_target_preview_and_outcome_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root,n=80);full_fixture(root,'test',12)
            p,flags,a=x.load_covariates(root,'train');t,_,b=x.load_covariates(root,'test')
            for name,(cat,num) in x.PANELS.items():
                self.assertEqual(list(a[name]),[*cat,*num]);self.assertFalse(set(a[name]).intersection([ID,'STUDYTYPE','PROGRESSDAY','PROGRESS']))
            rows,shift=x.target_audit(p,t,a,b)
            self.assertEqual(len(rows),4);self.assertTrue(rows.status.eq('small_preview_descriptive_only').all())
            self.assertTrue(shift.status.eq('small_preview_descriptive_only').all());self.assertNotIn(ID,shift)
            data=t.copy();data['PROGRESS']=0;data.to_csv(root/'test.csv',index_label=ID)
            with self.assertRaisesRegex(ValueError,'outcome'):x.load_covariates(root,'test')

    def test_preview_requires_exact_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ids=pd.Index(['t1','r1','t2','r2'],name=ID)
            test=pd.DataFrame({'STUDYTYPE':[1,2,1,2]},index=ids)
            a=pd.DataFrame({'prediction':[.2,.7,.8,.3]},index=ids);b=a.copy();b.loc[['t1','t2'],'prediction']=[.8,.2]
            a.to_csv(root/'a.csv');b.to_csv(root/'b.csv')
            out=x.compare_preview(test,root/'a.csv',root/'b.csv').set_index('studytype')
            self.assertEqual(out.loc[1,'changed_pairs'],1);self.assertTrue(out.loc[2,'exact_prediction_parity'])
            b.iloc[:-1].to_csv(root/'b.csv')
            with self.assertRaisesRegex(ValueError,'visible cohort'):x.compare_preview(test,root/'a.csv',root/'b.csv')

    def test_actual_grid_and_full_diagnostics(self):
        p,flags,views=cohort(100);rng=np.random.default_rng(400)
        panels={name:pd.DataFrame({**{c:rng.integers(0,3,len(p)).astype(float) for c in cat},
            **{c:rng.normal(size=len(p)) for c in num}},index=p.index) for name,(cat,num) in x.PANELS.items()}
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            path=Path(d);base.evaluate(p,flags,FakeExact(p,views),'full',2000,path)
            jobs=list(base.jobs(p,'full'));domains=list(base.prior.holdouts(flags))
            g=x.read_grid(path/'oof.csv',p,jobs);q=x.read_grid(path/'domain_oof.csv',p,domains,True)
            f,s,r=x.audit_jobs(p,flags,panels,jobs,g);f2,s2,r2=x.audit_jobs(p,flags,panels,domains,q,True)
            self.assertEqual(len(s+s2),52);self.assertEqual(len(r+r2),26)
            summary=x.summarize(pd.DataFrame(f+f2))
            for split in base.SEEDS:
                z=summary[(summary.scope=='outer')&(summary.split==split)&(summary.stratum=='all')&(summary.candidate=='v39_primary')]
                self.assertEqual(z.folds_present.item(),10)
            data=pd.read_csv(path/'oof.csv',dtype={ID:str});data.iloc[0,data.columns.get_loc('v39_primary')]=.999
            data.to_csv(path/'oof.csv',index=False)
            with self.assertRaisesRegex(ValueError,'blend changed'):x.read_grid(path/'oof.csv',p,jobs)

if __name__=='__main__':unittest.main()

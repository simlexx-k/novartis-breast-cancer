import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from v20 import search
from v20.inference import COLUMNS, COMPACT, MEMBERS, weighted_ranks
from v45 import __main__ as v


class V45Tests(unittest.TestCase):
    def test_route_and_nested_rank_rule(self):
        study = pd.Series([2,1,2,2,1],index=list('abcde'))
        ref = pd.Series([.1,.123456789012345,.9,.7,.234567891234567],index=list('abcde'))
        x = pd.DataFrame({'registry':[.8,.1,.4],COMPACT:[.4,.9,.8]},index=['d','a','c'])
        reg = study.index[study.eq(2)]
        w = weighted_ranks(x.loc[reg],v.V20_WEIGHTS)
        expected = (.8*ref.loc[reg].rank(pct=True)+.2*w.rank(pct=True)).round(12)
        pred = v.route(ref, study, x)
        pd.testing.assert_series_equal(pred.loc[reg],expected)
        pd.testing.assert_series_equal(pred.loc[study.index[study.eq(1)]],ref.loc[study.index[study.eq(1)]])
        changed = ref.copy(); changed.loc[['b','e']] = [1.,0.]
        pd.testing.assert_series_equal(v.route(changed,study,x).loc[reg],pred.loc[reg])
        pd.testing.assert_series_equal(v.route(ref.loc[['b','e']],study.loc[['b','e']],x.iloc[:0]),ref.loc[['b','e']])
        with self.assertRaises(ValueError): v.route(ref,study,x.iloc[:2])
        with self.assertRaises(ValueError): v.candidate(ref.loc[reg],x)

    def fixture(self, root):
        rng = np.random.default_rng(45)
        n = 180
        p = pd.DataFrame(dict(USUBJID=[f'p{i:04d}' for i in range(n)], STUDYTYPE=2,
                              PROGRESS=np.arange(n)%2, PROGRESSDAY=110+10*np.arange(n),
                              THERAPY2=np.arange(n)%2))
        p.to_csv(root/'train.csv',index=False)
        (root/'train').mkdir()
        for name,(day,_) in v.features.VISITS.items():
            rows = [(patient, d) for i,patient in enumerate(p.USUBJID) if i%3!=0 for d in (0,28,84)]
            pd.DataFrame(rows,columns=['USUBJID',day]).to_csv(root/'train'/f'{name}.csv',index=False)
        weights = dict(zip(MEMBERS,[.39,.20,.19,.10,.05,.03,.04]))
        frames = []
        for split,seeds in search.SEEDS.items():
            for seed in seeds:
                for k,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                    y=p.iloc[val]
                    frame=pd.DataFrame({c:pd.Series(rng.normal(size=len(y))).rank(pct=True) for c in COLUMNS})
                    frame['reference']=sum(w*frame[f'only_{c}'] for c,w in weights.items()).rank(pct=True)
                    frame['blend_30']=(.7*frame.reference+.3*frame.registry).rank(pct=True)
                    frames.append(frame.assign(USUBJID=y.USUBJID.to_numpy(),split=split,seed=seed,fold=k))
        oof=root/'oof.csv'; pd.concat(frames).to_csv(oof,index=False)
        patients,blocks=search.load_blocks(oof,root/'train.csv')
        by_split={s:[] for s in search.SEEDS}
        for b in blocks:
            x=v.controls(b).v20.to_numpy()
            by_split[b.key[0]].append(float(np.mean((x[b.i]>x[b.j])+.5*(x[b.i]==x[b.j]))))
        scores={s:float(np.mean(values)) for s,values in by_split.items()}
        choice=root/'v20.json'
        choice.write_text(json.dumps(dict(protocol='exploratory_cached_oof_v20',candidate='rc_046',weights=v.V20_WEIGHTS,promote=True,
                         oof_sha256=search.digest(oof),train_sha256=search.digest(root/'train.csv'),reference_sha=search.REFERENCE_SHA,score=scores)))
        reference=root/'reference.py'; reference.write_text('W_T2='+repr(weights)+'\n')
        return p,patients,blocks,oof,choice,reference,weights

    def test_full_report_and_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            _,p,b,oof,choice,ref,w=self.fixture(root)
            search.verify_reference(b,w)
            dest=root/'out'
            with patch.object(search,'reference_weights',return_value=w):
                d=v.run(root,oof,choice,ref,dest,12)
            self.assertEqual(d['folds'],30)
            self.assertTrue(d['checks']['full_grid'])
            self.assertFalse(d['submission_ready']); self.assertFalse(d['promote'])
            self.assertFalse(d['checks']['conditional_intervals'])
            for name in ('summary.csv','stability.csv','paired.csv','domain_pair_summary.csv','manifest.json','choice.json'):
                self.assertTrue((dest/name).is_file())
            q=pd.read_csv(dest/'domain_pair_folds.csv')
            folds=pd.read_csv(dest/'folds.csv')
            for axis in v.AXES:
                grouped=q[q.stratum.str.startswith(axis)].groupby(search.KEYS).pairs.sum()
                pd.testing.assert_series_equal(grouped,folds.set_index(search.KEYS).pairs.sort_index())
            # A changed frozen choice is never silently accepted.
            d=json.loads(choice.read_text());d['weights']={'registry':1.};choice.write_text(json.dumps(d))
            with self.assertRaises(ValueError): v.run(root,oof,choice,ref,dest,0)
            self.assertFalse((dest/'choice.json').exists())

    def test_gate_never_promotes_even_if_every_screen_check_passes(self):
        rows=[dict(split=s,seed=n,fold=k,v27_registry=.64,v45_primary=.65,v20=.66,v19_blend_30=.645)
              for s,ns in search.SEEDS.items() for n in ns for k in range(1,6)]
        f=pd.DataFrame(rows)
        summary=f.groupby('split')[['v27_registry','v45_primary','v20','v19_blend_30']].mean()
        stable=f.groupby(['split','seed'])[['v27_registry','v45_primary']].mean()
        strata=pd.DataFrame([dict(split=s,stratum=a+suffix,supported_folds=15,gain=.001)
                             for s in search.SEEDS for a in v.AXES for suffix in ('=0','=1',':mixed')])
        paired=pd.DataFrame([dict(split=s,baseline='v27_registry',lower=.001,draws=2000) for s in search.SEEDS])
        d=v.gate(summary,stable,f,paired,strata,2000)
        self.assertTrue(d['screen_ready']);self.assertFalse(d['promote']);self.assertFalse(d['submission_ready'])
        strata.loc[0,'gain']=-.006
        self.assertFalse(v.gate(summary,stable,f,paired,strata,2000)['screen_ready'])
        strata.loc[0,'supported_folds']=0
        self.assertFalse(v.gate(summary,stable,f,paired,strata,2000)['checks']['stratum_support'])


if __name__=='__main__':
    unittest.main()

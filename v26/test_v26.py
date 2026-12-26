"""Synthetic diagnostics, exact reconstruction checks and no-fit integration."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import features as engine
from threadpoolctl import threadpool_limits

from v20 import search
from v20.inference import weighted_ranks
from v21.test_v21 import cached
from v21.__main__ import fixed_v20
from v22.test_v22 import full_fixture
from v23 import __main__ as prior
from v23 import panel as stable
from v23 import runtime as pfn
from v23.test_v23 import fake_factory,wide
from v24 import runtime as trial
from v24 import __main__ as v24
from v24.test_v24 import frame
from v24.replay import capture_path,SHARED
from v25 import model as cox
from v25 import panel as clinical
from . import metrics as m
from .__main__ import read_grid,load_inputs,audit

ID=clinical.ID


class V26Tests(unittest.TestCase):
    def setUp(self): self.limits=threadpool_limits(limits=1)
    def tearDown(self): self.limits.restore_original_limits()

    def test_rescue_fraction_identity_and_oracle(self):
        base=np.array([0.,.5,1.,1.,0.])
        other=np.array([[1.,0.],[0.,1.],[0.,.5],[1.,1.],[.5,1.]])
        a=m.pair_metrics(base,other)
        np.testing.assert_allclose(a["gain"],a["rescue"]-a["damage"])
        np.testing.assert_allclose(a["gain"],a["score"]-a["baseline"])
        np.testing.assert_array_equal(a["exact_rescues"],[1,1])
        np.testing.assert_array_equal(a["exact_damages"],[1,0])
        o=m.oracle(base,other)
        self.assertAlmostEqual(o["oracle_credit"],1.)
        self.assertAlmostEqual(o["recoverable_error"],2.5)
        overlap=m.overlap(base,other,["a","b"])
        pair=next(r for r in overlap if r["head_a"]=="a" and r["head_b"]=="b")
        self.assertEqual(pair["intersection"],0)
        self.assertEqual(pair["union"],2)

    def test_comparable_pairs_ties_and_strata(self):
        idx=pd.Index(list("abcdef"),name=ID)
        y=pd.DataFrame(dict(PROGRESSDAY=[110,365,365,500,730,900],PROGRESS=[1,1,0,1,1,0]),index=idx)
        i,j=search.pairs(y)
        self.assertIn((1,2),set(zip(i,j)))
        g=pd.DataFrame(dict(group=[0.,1.,0.,1.,np.nan,1.]),index=idx)
        base=pd.Series([.8,.1,.6,1.,.2,.3],index=idx)
        masks=m.masks(y,g,i,j,base)
        for prefix in ("time:","margin:","group:group:"):
            np.testing.assert_array_equal(sum(a.astype(int) for k,a in masks.items() if k.startswith(prefix)),np.ones(len(i),int))
        r=m.overlay(base,base)
        np.testing.assert_allclose(r,base.rank(pct=True),rtol=0,atol=1e-12)

    def test_opportunities_require_consistency_and_support(self):
        rows=[]
        for split,seeds in search.SEEDS.items():
            for seed in seeds:
                for k in range(5):
                    for stratum,gain in (("all",.003),("group:x:both1",.012),("time:early_le365",.013),("group:x:both0",-.01)):
                        rows.append(dict(route="trial_screen",split=split,seed=seed,fold=k,stratum=stratum,
                            method="overlay20",candidate="head",gain=gain,baseline=.6,score=.6+gain,
                            rescue=.02,damage=.02-gain,pairs=150,share=.1,exact_rescues=10,exact_damages=5,
                            baseline_wrong=60,baseline_right=90))
        f=pd.DataFrame(rows)
        summary,seeds=m.summarize(f);o=m.opportunities(summary,seeds)
        self.assertEqual(o.signal.sum(),3)
        self.assertEqual(o.loc[o.stratum.eq("time:early_le365"),"kind"].iloc[0],"pair_diagnostic_only")
        f=f.loc[~((f.seed==42)&f.fold.isin([2,3]))]
        summary,seeds=m.summarize(f)
        self.assertFalse(m.opportunities(summary,seeds).signal.any())

    def test_read_grid_patient_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=full_fixture(root,n=150);oof,_=cached(root,raw)
            _,blocks=search.load_blocks(oof,root/"train.csv")
            rows=[]
            for b in blocks:
                s,n,k=b.key
                rows.append(b.frame[["reference"]].assign(split=s,seed=n,fold=k))
            f=pd.concat(rows);path=root/"fake.csv";f.to_csv(path,index_label=ID)
            self.assertEqual(len(read_grid(path,("reference",),blocks)),30)
            pd.concat([f,f.iloc[:1]]).to_csv(path,index_label=ID)
            with self.assertRaises(ValueError): read_grid(path,("reference",),blocks)

    def test_full_matched_integration_and_tamper(self):
        # Mimic complete cached data with the *actual* V23/V24/V25 formulas.
        # Manifest/source authentication is not exercised because pinned
        # reference and original private inputs are unavailable here.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=full_fixture(root,n=150);oof,choice=cached(root,raw)
            p,flags,views=stable.load(engine,wide(),root,"train")
            _,blocks=search.load_blocks(oof,root/"train.csv")
            w=fixed_v20(choice,oof,root/"train.csv")
            v23res,v24res,v25res=(root/s for s in ("v23","v24","v25"))
            for d in (v23res,v24res,v25res): d.mkdir()
            pf_cache=root/"pfn";trial_cache=root/"captures"
            a23=[];a24=[];a25=[]
            for b in blocks:
                v=b.frame.index;a=p.index[~p.index.isin(v)]
                pf,_,_=prior.cached_fit(fake_factory,views,p,a,v,pf_cache,"pfn")
                f=frame(v)
                for term in SHARED: f[term]=trial.rank(b.frame["only_"+term].to_numpy())
                f["reference"]=trial.combine(f)
                cap=capture_path(trial_cache,"base",a,v,"screen");cap.parent.mkdir(parents=True,exist_ok=True)
                f.to_csv(cap,index_label=ID)
                new,day=trial.replacement(f,pf.ensemble)
                ref=b.frame.reference;s,n,k=b.key;meta=dict(split=s,seed=n,fold=k)
                a23.append(pd.DataFrame(dict(registry_reference=ref,registry_v20=weighted_ranks(b.frame,w),
                    compact=pf.compact,compact_bag=pf.compact_bag,stable_bag=pf.stable_bag,ensemble=pf.ensemble,
                    proxy_compact=pfn.blend(ref,pf.compact),proxy_primary=pfn.blend(ref,pf.ensemble)),index=v).assign(**meta))
                a24.append(pd.DataFrame(dict(trial_reference=f.reference,day100_original=f[trial.DAY],
                    day100_replaced=day,original_pfn=f.spfn_t1,enhanced_pfn=pf.ensemble,
                    v23_final_proxy=pfn.blend(f.reference,pf.ensemble),v24_direct=new),index=v).assign(**meta))
                a25.append(pd.DataFrame(dict(trial_reference=f.reference,pooled=pf.compact,robust=pf.ensemble,
                    pooled_blend=cox.blend(f.reference,pf.compact),v25_primary=cox.blend(f.reference,pf.ensemble)),index=v).assign(**meta))
            for ds,out in ((a23,v23res),(a24,v24res),(a25,v25res)):
                pd.concat(ds).to_csv(out/"oof.csv",index_label=ID)
            (v25res/"manifest.json").write_text("{}")
            source=root/"stub"
            args=(engine,root,source,oof,choice,v23res,pf_cache,v24res,trial_cache,v25res)
            with patch("v26.__main__.v25.provenance",return_value={"v24_signature":"base"}),\
                 patch("v26.__main__.v25.validate_result"),\
                 patch("v26.__main__.v24.load_prior",return_value={"signature":"pfn"}),\
                 patch("v26.__main__.search.reference_weights"),\
                 patch("v26.__main__.search.verify_reference"),\
                 patch("v23.__main__.fit",side_effect=AssertionError("no refit allowed")):
                y,g,records,manifest=load_inputs(*args)
                dest=root/"out";dest.mkdir()
                result=audit(y,g,records,dest)
                self.assertFalse(result["promote"])
                self.assertFalse(result["new_model_fitted"])
                self.assertEqual(result["folds"],30)
                self.assertEqual(len(manifest["v24_capture_hashes"]),30)
                out=pd.read_csv(dest/"overall.csv")
                self.assertEqual(set(out.route),{"registry","trial_screen"})
                np.testing.assert_allclose(out.gain,out.rescue-out.damage,atol=1e-12)
                self.assertFalse(ID in pd.read_csv(dest/"fold_pair_metrics.csv"))
                # Tamper one reconstructed prior score; integration must stop.
                f=pd.read_csv(v24res/"oof.csv");f.loc[0,"original_pfn"]=0.
                f.to_csv(v24res/"oof.csv",index=False)
                with self.assertRaises(ValueError): load_inputs(*args)


if __name__=="__main__": unittest.main()

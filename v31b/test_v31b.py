"""Synthetic tests only. No actual external cohort or permission claims."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from v25.model import RiskSet
from v27.test_v27 import fixture_records
from v24.test_v24 import frame
from . import approval, model
from .__main__ import evaluate, gate, COLUMNS
from v28.__main__ import EXPECTED
from v20 import search


def fake_source(path):
    n=125
    rng=np.random.default_rng(3102)
    meno=rng.integers(0,2,n);stage=rng.integers(0,2,n)
    pd.DataFrame(dict(Menopausal=meno,Sinc=stage,Age=rng.integers(40,81,n),
        PFS=4+rng.exponential(15,n),PD=(np.arange(n)%4!=0).astype(int),
        arbitrary_identifier=np.arange(n))).to_csv(path,index=False)
    spec=approval.template()
    spec.update(reviewed_by="SYNTHETIC UNIT TEST ONLY",review_date="2026-12-27",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    spec["attestations"]={k:True for k in approval.ATTESTATIONS}
    spec["evidence"]={k:"Synthetic fixture only, not real-world clearance" for k in approval.REQUIRED_EVIDENCE}
    spec["feature_evidence"]={k:"Synthetic fixture only" for k in approval.FEATURES}
    return spec


class V31BTests(unittest.TestCase):
    def test_fail_closed(self):
        with patch("pathlib.Path.read_bytes",side_effect=AssertionError("External file touched")):
            with self.assertRaisesRegex(ValueError,"BLOCKED"):
                model.external_prior("no-file.xlsx",approval.template())
        self.assertTrue(approval.problems(approval.template()))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fake.csv";spec=fake_source(p)
            self.assertFalse(approval.problems(spec))
            spec["features"]=["postmenopause","METALOC3"]
            self.assertTrue(approval.problems(spec))

    def test_prior_and_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fake.csv";spec=fake_source(p)
            b,info=model.external_prior(p,spec)
            self.assertEqual(len(b),2)
            self.assertEqual(info["n_landmark"],125)
            self.assertTrue(np.isfinite(b).all())
            p.write_text(p.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                model.external_prior(p,spec)

    def test_mapping_design_gradient(self):
        raw=pd.DataFrame(dict(MENOSTAT=[1,2,99],STAGEINIT=[0,8,99],AGEGROUP=[2,3,99]))
        x=model.features(raw,["postmenopause","de_novo","age60"])
        np.testing.assert_array_equal(x.iloc[:2].to_numpy(),[[0,0,0],[1,1,1]])
        self.assertTrue(x.iloc[2].isna().all())
        a=pd.DataFrame({"a":[0.]*20+[1.]*20,"b":[1.,0.]*20})
        q=pd.DataFrame({"a":[np.nan,1.],"b":[0.,np.nan]})
        aa,bb=model.design(a,q)
        np.testing.assert_array_equal(bb,[[.5,0],[1,.5]])
        np.testing.assert_array_equal(aa,model.design(a,q*0)[0])
        t=np.arange(1,41);e=np.arange(40)%3!=0
        risk=RiskSet(t,e,np.arange(40));center=np.array([.2,-.1])
        err=check_grad(lambda b:model.loss(b,aa,risk,center)[0],
                       lambda b:model.loss(b,aa,risk,center)[1],np.array([.03,.04]))
        self.assertLess(err,1e-6)

    def test_gate(self):
        f=pd.DataFrame([dict(zip(search.KEYS,key),**dict(zip(COLUMNS,[.64,.65,.64,.66,.6505,.653])))
            for key in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
            folds=15,wins=15,draws=2000) for s in search.SEEDS
            for c,g in (("v27_primary",.003),("registry_blend",.0025))])
        d=pd.DataFrame([dict(domain=f"{k}={v}",registry_head=.60,adapted_head=.61,gain=.01)
            for k in ("monitored","surveys","therapy2") for v in (0,1)])
        r=gate(f,b,d,True,2000)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        b.loc[0,"lower"]=-.001
        self.assertFalse(gate(f,b,d,True,2000)["screen_ready"])

    def test_full_synthetic_screen(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            n=np.arange(len(p))
            raw=pd.DataFrame(dict(MENOSTAT=1+n%2,STAGEINIT=np.where((n//2)%2,8,3)),index=p.index)
            view=model.features(raw,["postmenopause","de_novo"])
            rng=np.random.default_rng(312)
            flags=pd.DataFrame({k:rng.random(len(p))<.5 for k in ("monitored","surveys","therapy2")},index=p.index)
            external=root/"synthetic.csv";spec=fake_source(external)
            center,_=model.external_prior(external,spec)
            dest=root/"screen";dest.mkdir()
            r=evaluate(p,[(b,frame(b.frame.index)) for b,_ in records],flags,view,center,dest,2000)
            self.assertEqual(r["folds"],30);self.assertFalse(r["promote"])
            self.assertTrue(r["checks"]["repeatability"])
            oof=pd.read_csv(dest/"oof.csv")
            self.assertEqual(len(oof),6*len(p))
            self.assertFalse(oof.duplicated(["split","seed","USUBJID"]).any())
            self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),6)
            self.assertEqual(len(pd.read_csv(dest/"paired.csv")),4)
            with self.assertRaisesRegex(ValueError,"overlap"):
                model.fit(view,p,p.index[:3],center)
            # With a zero prior the adaptation must exactly equal its matched control.
            pred=model.fit(view,p.iloc[:100],p.index[100:],np.zeros(2))
            np.testing.assert_array_equal(pred.registry_head,pred.adapted_head)


if __name__=="__main__":
    unittest.main()

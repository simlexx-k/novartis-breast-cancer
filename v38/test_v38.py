"""Synthetic provenance, routing and cached-replay tests (no private data or fits)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v23 import __main__ as prior
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from v29 import __main__ as v29
from v29.test_v29 import finish
from v35.test_v35 import synthetic_views
from v37 import __main__ as v37
from .runtime import blend,route
from . import __main__ as audit


def synthetic_fit(module,views,y,q):
    result={}
    for name,x in views.items():
        a,b,c=[x.loc[q,k].fillna(0).rank(pct=True) for k in (0,1,2)]
        result[name]=pd.DataFrame(dict(kernel_control=a,tree_plain=b,tree_gap=c,
                                     tree_pair=(.5*b+.5*c).rank(pct=True)),index=q)
    return result,dict(query_changed={k:1. for k in v37.PERTURBATIONS})


class V38Tests(unittest.TestCase):
    def test_fixed_blend_and_trial_only_routing(self):
        idx=pd.Index(list("abcdef"))
        inc=pd.Series([.3,1.,.3,.8,.2,.5],index=idx)
        h=pd.Series([.5,.9,.2,.5,.8,.3],index=idx)
        pd.testing.assert_series_equal(blend(inc,h),(.9*inc.rank(pct=True)+.1*h.rank(pct=True)).round(12))
        study=pd.Series([1,2,2,1,2,1],index=idx)
        q=study.index[study.eq(1)]
        routed=route(inc,study,h.loc[q])
        pd.testing.assert_series_equal(routed.loc[q],blend(inc.loc[q],h.loc[q]))
        pd.testing.assert_series_equal(routed.loc[study.eq(2)],inc.loc[study.eq(2)])
        pd.testing.assert_series_equal(route(inc,study*0+2,h.iloc[:0]),inc)
        self.assertEqual(blend(inc.iloc[:1],h.iloc[:1]).iloc[0],.5)
        for a,b in ((inc,h.iloc[::-1]),(inc,h*2),(inc,h*float("nan"))):
            with self.assertRaises(ValueError):blend(a,b)
        with self.assertRaises(ValueError):route(inc,study,h)

    def test_gate_is_audit_not_promotion(self):
        data={k:.64 for k in audit.COLUMNS}
        data.update(v27_primary=.645,v28_primary=.649,v29_primary=.646,v38_primary=.647)
        f=pd.DataFrame([dict(zip(search.KEYS,k),pairs=100,**data) for k in sorted(EXPECTED)])
        paired=pd.DataFrame([dict(split=s,baseline=k,model="selected",gain=data["v38_primary"]-data[k],
                                  lower=data["v38_primary"]-data[k]-.0002,
                                  upper=data["v38_primary"]-data[k]+.0002,
                                  wins=15 if data["v38_primary"]>data[k] else 0,folds=15,draws=2000)
                             for s in search.SEEDS for k in audit.BOOT[:-1]])
        r=audit.gate(f,paired,2000)
        self.assertTrue(r["audit_ready"])
        self.assertFalse(r["promote"])
        self.assertLess(r["comparative_gains"]["v28_primary"]["original"],0)
        paired.loc[paired.baseline.eq("v27_primary"),"lower"]=0
        self.assertFalse(audit.gate(f,paired,2000)["audit_ready"])
        with self.assertRaises(ValueError):audit.gate(f,paired.iloc[:-1],2000)

    def test_cache_reconstruction_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            old29=root/"v29";old29.mkdir()
            core29={"synthetic":29}
            r29=v29.evaluate(p,exact,2000,old29)
            finish(old29,r29,core29,v29.FILES)
            old37=root/"v37";old37.mkdir()
            rng=np.random.default_rng(373)
            flags=pd.DataFrame({k:rng.random(len(p))<.5 for k in v37.panel.DOMAINS},index=p.index)
            with patch.object(v37.model,"fit",synthetic_fit):
                r37=v37.evaluate(None,p,exact,flags,synthetic_views(p.index),old37,"screen",2000)
            (old37/"view_audit.csv").write_text("fixture\n1\n")
            (old37/"choice.json").write_text(json.dumps(r37))
            repo=Path(__file__).resolve().parent.parent
            core28,train={"synthetic":28},{"train.csv":"synthetic"}
            core37=audit.v37_core(repo,core28,train,2000,"synthetic")
            manifest37=dict(**core37,signature=prior.key_of(core37),
                            result_hashes={k:search.digest(old37/k) for k in v37.FILES})
            (old37/"manifest.json").write_text(json.dumps(manifest37))
            dest=root/"audit";dest.mkdir()
            with patch.object(v37.model,"fit",side_effect=AssertionError("Unexpected fit")):
                _,g29=audit.verify_v29(old29,core29,exact)
                _,g37=audit.verify_v37(old37,core28,train,exact,repo)
                result=audit.evaluate(p,exact,g37,g29,2000,dest)
            self.assertEqual(result["folds"],30)
            self.assertFalse(result["promote"])
            data=pd.read_csv(dest/"oof.csv",dtype={"USUBJID":str})
            self.assertEqual(len(data),6*len(p))
            self.assertFalse(data.duplicated(["split","seed","USUBJID"]).any())
            stored=pd.read_csv(old37/"oof.csv")
            np.testing.assert_array_equal(data.v38_primary,stored.kernel_overlay)
            pairs=pd.read_csv(dest/"paired.csv")
            self.assertEqual(len(pairs),12)
            self.assertTrue(pairs.draws.eq(2000).all())
            err=pd.read_csv(dest/"pair_errors.csv")
            np.testing.assert_allclose(err.gain,err.rescue-err.damage,atol=1e-14)
            # Even a rewritten file digest must not hide an altered overlay.
            stored.loc[0,"kernel_overlay"]=.012345
            stored.to_csv(old37/"oof.csv",index=False)
            manifest37["result_hashes"]["oof.csv"]=search.digest(old37/"oof.csv")
            (old37/"manifest.json").write_text(json.dumps(manifest37))
            with self.assertRaisesRegex(ValueError,"Cached reconstruction mismatch"):
                audit.verify_v37(old37,core28,train,exact,repo)


if __name__=="__main__":
    unittest.main()

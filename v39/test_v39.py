"""Synthetic tests of exact matched kernel scoring, fresh folds and cache guards."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from probit_tuning import fit_kernel_arrays
from v20 import search
from v24.test_v24 import frame
from v24.replay import capture_path
from v33.test_v33 import ClinicalStub
from v33.model import RIDGE,combine
from v35.test_v35 import synthetic_views
from v36.model import prepare
from v38.runtime import blend as v38_blend
from . import model
from . import __main__ as v39

ID=model.ID


def cohort(n=150):
    rng=np.random.default_rng(390)
    ids=pd.Index([f"patient{i:03}" for i in range(n)],name=ID)
    p=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=rng.integers(100,3000,n),
                        PROGRESS=rng.integers(0,2,n)),index=ids)
    flags=pd.DataFrame({k:rng.random(n)<.5 for k in model.panel.DOMAINS},index=ids)
    return p,flags,synthetic_views(ids)


class FakeExact:
    """Only the expensive private reference is replaced by a synthetic capture."""
    def __init__(self,p,views):
        self.p,self.views=p,views
    def exact(self,a,v):
        return frame(v),False,"synthetic-exact"
    def kernel(self,a,v):
        x,info=model.fit(ClinicalStub,self.views,self.p.loc[a],v)
        return x,info,False,"synthetic-kernel"


class V39Tests(unittest.TestCase):
    def test_fresh_grid_and_subsets(self):
        p,_,_=cohort()
        all_jobs=list(v39.jobs(p,"full"))
        self.assertEqual(len(all_jobs),20)
        self.assertEqual(len(list(v39.jobs(p,"quick"))),10)
        self.assertEqual(len(list(v39.jobs(p,"smoke"))),2)
        old_seeds={n for ns in search.SEEDS.values() for n in ns}
        covered={}
        for k,a,v in all_jobs:
            self.assertNotIn(k[1],old_seeds)
            self.assertFalse(len(a.intersection(v)))
            self.assertEqual(set(a).union(v),set(p.index))
            covered.setdefault(k[:2],[]).extend(v)
        for ids in covered.values():
            self.assertEqual(len(ids),len(p))
            self.assertEqual(set(ids),set(p.index))
        sets={k:tuple(v) for k,a,v in all_jobs}
        for mode in ("smoke","quick"):
            for k,a,v in v39.jobs(p,mode):
                self.assertEqual(tuple(v),sets[k])

    def test_same_v37_kernel_and_fixed_weights(self):
        p,_,views=cohort(100);a,v=p.index[:80],p.index[80:]
        with threadpool_limits(limits=1):
            h,info=model.fit(ClinicalStub,views,p.loc[a],v)
            az,t,_=prepare(ClinicalStub,views,a,v)
            raw=fit_kernel_arrays(az,p.loc[a],np.vstack(list(t.values())),
                                  pd.RangeIndex(len(v)*len(t)),[RIDGE])[RIDGE]
            for k,name in enumerate(model.panel.VIEWS):
                expected=combine(ClinicalStub,raw.iloc[k*len(v):(k+1)*len(v)].set_axis(v))
                pd.testing.assert_series_equal(h[name],expected,check_names=False)
            changed={k:x.copy() for k,x in views.items()}
            for k in model.panel.VIEWS[1:]:
                changed[k].loc[a]=1e7
            hh,ii=model.fit(ClinicalStub,changed,p.loc[a],v)
            pd.testing.assert_frame_equal(h,hh)
            self.assertEqual(info,ii)
        r=frame(v)
        output=model.scores(r.reference,r.reference,h.full)
        pd.testing.assert_series_equal(output.v38_control,v38_blend(r.reference,h.full),check_names=False)
        pd.testing.assert_series_equal(output.v39_primary,
                         (.5*r.reference.rank(pct=True)+.5*h.full.rank(pct=True)).round(12),
                         check_names=False)
        with self.assertRaises(ValueError):
            model.scores(r.reference,r.reference,h.full.iloc[::-1])

    def test_cache_reuse_and_tamper(self):
        p,_,views=cohort(100);a,v=p.index[:80],p.index[80:]
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            cache=Path(d)
            runner=v39.Replayer(None,None,"stub",None,cache,"fixture",ClinicalStub,views,p)
            def replay(*args):
                path=capture_path(cache,"fixture",a,v,"exact")
                if path.exists():
                    return v39.read_capture(path,v),True
                path.parent.mkdir(parents=True,exist_ok=True)
                f=frame(v);f.to_csv(path,index_label=ID)
                return f,False
            with patch.object(v39,"proxy_replay",side_effect=replay):
                f,hit,h=runner.exact(a,v)
                self.assertFalse(hit)
                g,hit,hh=runner.exact(a,v)
                self.assertTrue(hit)
                self.assertEqual(h,hh)
                pd.testing.assert_frame_equal(f,g)
                path=capture_path(cache,"fixture",a,v,"exact")
                path.write_text(path.read_text()+"\n")
                with self.assertRaisesRegex(ValueError,"Changed"):
                    runner.exact(a,v)
            x,info,hit,h=runner.kernel(a,v)
            self.assertFalse(hit)
            with patch.object(model,"fit",side_effect=AssertionError("Repeated kernel fit")):
                z,detail,hit,hh=runner.kernel(a,v)
            self.assertTrue(hit);self.assertEqual(h,hh);self.assertEqual(info,detail)
            pd.testing.assert_frame_equal(x,z)
            path=cache/"kernel"/(v39.cache_key("fixture",a,v)+".csv")
            path.write_text(path.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"Changed"):
                runner.kernel(a,v)

    def test_full_reports_and_preliminary_modes(self):
        p,flags,views=cohort()
        runner=FakeExact(p,views)
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            for mode,n,dom in (("smoke",2,0),("quick",10,0),("full",20,6)):
                dest=Path(d)/mode;dest.mkdir()
                r,hashes=v39.evaluate(p,flags,runner,mode,2000,dest)
                self.assertEqual(r["folds"],n)
                self.assertEqual(len(hashes),n+dom)
                self.assertEqual(r["domain_holdouts"],dom)
                self.assertFalse(r["promote"])
                self.assertEqual(len(pd.read_csv(dest/"stress_folds.csv")),n*5)
                self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),dom)
                oof=pd.read_csv(dest/"oof.csv")
                self.assertFalse(oof.duplicated(["split","seed",ID]).any())
                if mode=="full":
                    self.assertEqual(len(oof),4*len(p))
                    self.assertEqual(len(pd.read_csv(dest/"paired.csv")),2*(len(model.BOOT)-1))
                    self.assertEqual(len(pd.read_csv(dest/"domain_oof.csv")),3*len(p))
                else:
                    self.assertFalse(r["submission_ready"])

    def test_gate_fixed_candidate_and_transport(self):
        # Numeric fixture only, not fitted evidence.
        data={k:.64 for k in model.COLUMNS}
        data.update(v27_primary=.65,v38_control=.651,kernel_control=.659,
                    blend_25=.652,blend_75=.66,v39_primary=.654)
        f=pd.DataFrame([dict(zip(v39.KEYS,k),pairs=100,**data) for k in sorted(v39.expected("full"))])
        paired=pd.DataFrame([dict(split=s,model="selected",baseline=k,gain=data["v39_primary"]-data[k],
            lower=data["v39_primary"]-data[k]-.0001,upper=data["v39_primary"]-data[k]+.0001,
            wins=10 if data["v39_primary"]>data[k] else 0,folds=10,draws=2000)
            for s in v39.SEEDS for k in model.BOOT[:-1]])
        d=pd.DataFrame([dict(domain=k,pairs=100,**data) for k in sorted(v39.DKEYS)])
        st=pd.DataFrame([dict(zip(v39.KEYS,k),view=v,kernel_full=.659,kernel_stress=.649,kernel_gain=-.01,
                          primary_full=.654,primary_stress=.651,primary_gain=-.003,
                          primary_drift=.02,changed=.5)
                          for k in sorted(v39.expected("full")) for v in model.panel.VIEWS[1:]])
        r=v39.gate(f,paired,d,st,"full",2000)
        self.assertTrue(r["submission_ready"])
        self.assertFalse(r["promote"])
        self.assertEqual(r["primary_weight"],.5)
        # Even if the diagnostic 75% is stronger, the fixed arm is unchanged.
        self.assertGreater(data["blend_75"],data["v39_primary"])
        d.loc[0,"v39_primary"]=.62
        self.assertFalse(v39.gate(f,paired,d,st,"full",2000)["submission_ready"])
        d.loc[0,"v39_primary"]=.654
        st.loc[st.view.eq("combined"),["primary_stress","primary_gain"]]=[.64,-.014]
        self.assertFalse(v39.gate(f,paired,d,st,"full",2000)["submission_ready"])
        with self.assertRaises(ValueError):
            v39.gate(f,paired,d,st.iloc[:-1],"full",2000)


if __name__=="__main__":unittest.main()

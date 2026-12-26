"""V24 synthetic reconstruction, leakage guards, tooling and promotion tests."""
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd
import features as engine
from v20.search import load_blocks
from v21.test_v21 import cached
from v22.test_v22 import full_fixture
from v23.test_v23 import wide,fake_factory
from v23 import __main__ as prior
from v23.panel import load
from . import instrument as ins
from .runtime import ID,WEIGHTS,DAY,FIELDS,rank,combine,original_day,verify,replacement,route,read_capture
from .replay import write_fold,proxy_replay,SHARED
from .__main__ import gate,evaluate,domain_component,load_pfn_cache,verify_query_views

# Only the source layout and capture contract, not the real reference/model.
def synthetic_source():
    return f"""import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata
ID = "USUBJID"
IS_KAGGLE = False
def find_data_root(): return Path.cwd()
ROOT = find_data_root()
def rank01(a):
    a = np.asarray(a,float)
    return rankdata(a)/len(a) if len(a)>1 else np.full_like(a,.5)
def run_c3_discrete_haz(*args):
    c_dh = .63
{ins.HAZARD_CHECK}
    return rank01([2,1,0]), np.zeros(0)
class PW:
    def load_pfn_for_trial(self,*args): return None, pd.DataFrame({{"risk":[3,1,2]}})
    def trial_pfn_ranks(self,est,x): return x.risk
pw=PW()
class OH:
    def our_heads(self,*args): raise AssertionError("registry head not needed")
oh=OH()
class V1:
    def main(self): pass
v1=V1()
def main():
    train=pd.read_csv(ROOT/"train.csv")
    test=pd.read_csv(ROOT/"test.csv",dtype={{ID:str}})
    tr_tabs=te_tabs=T=E=None
    idx1=np.flatnonzero(test.STUDYTYPE.eq(1))
    n_te1=len(idx1)
    n_te2=len(test)-n_te1
    spfn_t1=None
{ins.PFN_IF}
        spfn_est, spfn_x_te = pw.load_pfn_for_trial(train, tr_tabs, T, E, test, te_tabs)
{ins.TRIAL_PFN_LINE}
    # 4. Exact Proven V1 Probit Ensemble (10x5 = 50-fold ultra-low-variance + Full-Refit!)
    v1.main()
    v1_aligned=rank01([1,3,2])
    dh_t1,dh_t2=run_c3_discrete_haz()
    # 6. Harrell-C Aligned Wide_Clin_Super (ST=1) & Exact Compact IPCW+Pair (ST=2)
{ins.REGISTRY_HEAD}
    t1s, t2s = {{}}, {{}}
    if n_te1 > 0:
        w1=rank01([3,2,1])
        tc1=rank01([2,1,3])
{ins.BASE_LINE}
{ins.DAY_LINE}
        t1s["Wide_Exact"]=w1
        t1s["Trio_ST1"]=tc1
        t1s["Day100_Trial"]=d1
        t1s["V1_Exact_C3"]=rank01(v1_aligned[idx1])
        t1s["C3_DiscreteHaz"]=rank01(dh_t1)
        t1s["DK_Exact"]=rank01([3,1,2])
        t1s["Wide_Clin_Super"]=rank01([2,3,1])
    W_T1 = {WEIGHTS!r}
    pred = np.full(len(test),np.nan)
    if n_te1 > 0:
{ins.PRED_LINE}
{ins.MARKER}
    pd.DataFrame({{ID:test[ID],"prediction":test[ID].map(pred_map)}}).to_csv("submission.csv",index=False)
if __name__=="__main__": main()
"""


def frame(ids):
    rng=np.random.default_rng(24)
    f=pd.DataFrame({k:rank(rng.normal(size=len(ids))) for k in FIELDS},index=ids)
    f[DAY]=original_day(f)
    f["reference"]=combine(f)
    return f


class V24Tests(unittest.TestCase):
    def test_nested_reconstruction_and_tampering(self):
        ids=pd.Index(list("abcdef"),name=ID)
        f=frame(ids)
        self.assertTrue(verify(f))
        same,day=replacement(f,f.spfn_t1)
        np.testing.assert_array_equal(same,f.reference)
        np.testing.assert_array_equal(day,f[DAY])
        head=pd.Series(rank(-f.spfn_t1),index=ids)
        new,day=replacement(f,head)
        expected=f.copy()
        expected[DAY]=rank(.65*f.d1_base+.35*rank(head))
        np.testing.assert_array_equal(new,combine(expected))
        np.testing.assert_array_equal(day,expected[DAY])
        self.assertFalse(np.array_equal(day,f[DAY]))
        f.loc["a",DAY]=0.
        with self.assertRaises(ValueError): verify(f)
        self.assertEqual(rank([9.])[0],.5)

    def test_route_registry_and_empty(self):
        ids=pd.Index(list("abcdef"),name=ID)
        f=frame(ids[::2])
        base=pd.Series([f.reference.iloc[0],.123456789012345,f.reference.iloc[1],.7,f.reference.iloc[2],1.],index=ids,name="prediction")
        study=pd.Series([1,2,1,2,1,2],index=ids)
        head=pd.Series([.1,.8,.4],index=f.index)
        out=route(base,study,f,head)
        pd.testing.assert_series_equal(out[study.eq(2)],base[study.eq(2)])
        np.testing.assert_array_equal(out[study.eq(1)],replacement(f,head)[0])
        pd.testing.assert_series_equal(route(base,study*0+2,f.iloc[:0],head.iloc[:0]),base)

    def test_pin_and_source_hooks(self):
        src=synthetic_source()
        with self.assertRaises(ValueError): ins.checked_source(src)
        with patch.object(ins,"REFERENCE_SHA",ins.digest(src)):
            capture=ins.capture_source(src)
            self.assertIn(ins.PFN_IF,capture)
            self.assertIn(ins.HAZARD_CHECK,capture)
            self.assertIn(ins.REGISTRY_HEAD+"\n",capture)
            exact=ins.fold_source(src)
            self.assertIn("if n_te2 > 0 else {}",exact)
            self.assertNotIn(ins.PFN_IF,exact)
            screen=ins.screening_source(src)
            self.assertNotIn("    v1.main()",screen)
            self.assertIn("V24 SCREEN ONLY",screen)
            for s in (capture,exact,screen): compile(s,"fixture","exec")

    def test_proxy_worker_and_cache_separation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root);p=pd.read_csv(root/"train.csv",dtype={ID:str}).set_index(ID)
            a,v=p.index[:-3],p.index[-3:]
            folder=root/"fold";folder.mkdir()
            write_fold(engine,folder,root,a,v)
            q=pd.read_csv(folder/"test.csv",dtype={ID:str})
            self.assertEqual(q[ID].tolist(),v.tolist())
            self.assertTrue(q.STUDYTYPE.eq(1).all())
            self.assertFalse(set(engine.TARGETS)&set(q))
            self.assertTrue(pd.read_csv(folder/"train.csv").STUDYTYPE.eq(2).all())
            for name in (*engine.VISITS,*engine.HISTORY):
                self.assertTrue(pd.read_csv(folder/"test"/f"{name}.csv",dtype={ID:str})[ID].isin(v).all())
            with self.assertRaises(ValueError): write_fold(engine,folder,root,a,v.append(a[:1]))
            bundle=root/"bundle";bundle.mkdir()
            (bundle/"survivalpfn_v0.1.pt").touch();(bundle/"survivalpfn-inference").mkdir()
            shared=pd.DataFrame({SHARED[0]:rank([3,1,2]),SHARED[1]:rank([1,2,3])},index=v)
            src=synthetic_source()
            with patch.object(ins,"REFERENCE_SHA",ins.digest(src)):
                x,hit=proxy_replay(engine,root,src,bundle,a,v,root/"cache","fixture","exact")
                self.assertFalse(hit)
                y,hit=proxy_replay(engine,root,src,bundle,a,v,root/"cache","fixture","screen",shared)
                self.assertFalse(hit)
                self.assertFalse(x[SHARED[0]].equals(y[SHARED[0]]))
                again,hit=proxy_replay(engine,root,src,bundle,a,v,root/"cache","fixture","exact")
                self.assertTrue(hit)
                pd.testing.assert_frame_equal(x,again)
            self.assertEqual(len(list((root/"cache").rglob("*.log"))),2)

    def test_gate(self):
        s=pd.DataFrame(dict(trial_reference=[.63,.631],v24_direct=[.64,.642]),index=["original","repeat"])
        d=pd.DataFrame(dict(gain=[.001]*6))
        b=pd.DataFrame(dict(split=["original","repeat"],baseline=["trial_reference"]*2,lower=[.001,.002]))
        self.assertTrue(gate(s,b,d,"full",30,2000)["promote"])
        self.assertFalse(gate(s,b,d,"screen-full",30,2000)["promote"])
        self.assertFalse(gate(s,b,d,"quick",10,2000)["promote"])
        b.loc[0,"lower"]=-.001
        self.assertFalse(gate(s,b,d,"full",30,2000)["promote"])

    def test_matched_screen_and_cache_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=full_fixture(root,n=150)
            oof,_=cached(root,raw)
            _,blocks=load_blocks(oof,root/"train.csv")
            p,flags,views=load(engine,wide(),root,"train")
            verify_query_views(engine,wide(),root,views)
            cache=root/"pfn";dest=root/"out";dest.mkdir()
            a,v=p.index[:-10],p.index[-10:]
            with self.assertRaises(FileNotFoundError): load_pfn_cache(p,views,a,v,cache,"fixture")
            for b in blocks:
                v=b.frame.index;a=p.index[~p.index.isin(v)]
                prior.cached_fit(fake_factory,views,p,a,v,cache,"fixture")
            for _,a,v in prior.holdouts(flags):
                prior.cached_fit(fake_factory,views,p,a,v,cache,"fixture")
            domains=domain_component(p,flags,views,cache,"fixture")
            self.assertEqual(len(domains),6)
            def replay(engine,root,source,bundle,a,v,cache,signature,kind,shared):
                self.assertEqual(kind,"screen")
                self.assertTrue(shared.index.equals(v))
                self.assertEqual(len(a.intersection(v)),0)
                return frame(v),False
            c=evaluate(engine,root,"fixture",root,p,views,blocks,domains,dest,root/"cache","fixture",
                       cache,"fixture","screen",0,replayer=replay)
            self.assertFalse(c["promote"])
            self.assertEqual(len(pd.read_csv(dest/"folds.csv")),10)

    def test_notebook_namespace(self):
        from .build import notebook,code
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_fixture(root);q=full_fixture(root,"test",6)
            order=q[ID].iloc[::-1].tolist()
            pd.DataFrame({ID:order,"prediction":0.}).to_csv(root/"sample_submission.csv",index=False)
            ids=pd.Index(q.loc[q.STUDYTYPE.eq(1),ID],name=ID)
            terms=frame(ids)
            base=pd.Series([.11,.123456789012345,.6,.8,.91,1.],index=q[ID],name="prediction")
            base.loc[ids]=terms.reference
            def book(parts):
                return {"cells":[{"cell_type":"code","source":part} for part in parts]}
            stub=ModuleType("build_v18")
            stub.assemble=lambda title,parts:book(parts)
            stub.book_b=lambda *args:book(["from pathlib import Path\nimport pandas as pd\nroot=Path('.')\ncheckpoint=root/'fake.pt'\n"
                +f"pd.DataFrame({{'USUBJID':{base.index.tolist()!r},'prediction':{base.tolist()!r}}}).to_csv('submission.csv',index=False)\n"
                +f"Path({ins.CAPTURE!r}).write_text({terms.to_csv(index_label=ID)!r})\n"
                +"def route(*args): raise ValueError('legacy symbol')\n"])
            with patch.dict("sys.modules",{"build_v18":stub}),patch("v24.build.capture_source",lambda s:s):
                cells=code(notebook("stub",Path(engine.__file__).read_text(),"stub"))
            old=Path.cwd()
            try:
                os.chdir(root);env={}
                for k,c in enumerate(cells):
                    exec(compile(c,f"cell-{k}","exec"),env)
                    if "v24_panel" in env:
                        env["v24_panel"].wide_module=lambda _:wide()
                    if "v24_pfn" in env:
                        env["v24_pfn"].make_factory=lambda _:fake_factory
                out=pd.read_csv("submission.csv",converters={"prediction":float}).set_index(ID)
                self.assertEqual(out.index.tolist(),order)
                self.assertFalse(Path(ins.CAPTURE).exists())
                reg=q.loc[q.STUDYTYPE.eq(2),ID]
                np.testing.assert_array_equal(out.loc[reg,"prediction"],base.loc[reg])
            finally:
                os.chdir(old)


if __name__=="__main__": unittest.main()

"""Synthetic tests for the pre-index cutoff, order features, fit and screen gate."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

import features as engine
from v25.model import RiskSet
from v27.test_v27 import fixture_records
from v24.test_v24 import frame
from v20 import search
from . import panel, model
from .__main__ import evaluate, gate, EXPECTED, COLUMNS

ID=panel.ID


def med(rows):
    return pd.DataFrame(rows,columns=[ID,*panel.MED])


def history_fixture(root,ids):
    rows=[]
    for i,pid in enumerate(ids):
        # Heterogeneous, non-overlapping pre-index records. Synthetic only.
        a=1+i%3;b=1+(i//3)%3
        rows += [(pid,-430-i,-310-i,a,1,1+i%4,1),
                 (pid,-220-i,-40-i,b,2,1+(i+1)%4,2)]
        if i%4==0:
            rows.append((pid,-20,np.nan,3,2,4,1))
    med(rows).to_csv(root/"train/PriorMED.csv",index=False)


class V31Tests(unittest.TestCase):
    def test_preindex_and_duplicates(self):
        ids=pd.Index(["a","b","c"],name=ID)
        baseline=med([("a",-200,-150,1,1,2,1),("a",-100,-20,2,2,3,2),
                      ("b",-10,20,3,1,4,2)])
        u,s=panel.history(ids,baseline)
        self.assertAlmostEqual(s.loc["a","seq_transition_1_2"],np.log(2))
        self.assertAlmostEqual(s.loc["a","seq_switch_fraction"],1.)
        self.assertAlmostEqual(s.loc["a","seq_last_pair_gap"],np.log(51))
        self.assertTrue(np.isnan(u.loc["b","hist_PTMEDBRESP_4_count"]))
        self.assertEqual(s.loc["b","seq_n_ordered_pairs"],0.)
        self.assertTrue(np.isnan(s.loc["c","seq_switch_fraction"]))
        modified=baseline.copy()
        modified.loc[2,["PTMEDENDDAY","PTMEDBRESP","PTMEDREAS"]]=[90,1,1]
        modified=pd.concat([modified,baseline.iloc[:1],
                            med([("a",0,5,3,2,4,1),("c",10,40,4,3,1,2)])])
        a,b=panel.history(ids,modified.sample(frac=1,random_state=3))
        pd.testing.assert_frame_equal(a,u);pd.testing.assert_frame_equal(b,s)
        with self.assertRaises(ValueError):
            panel.history(ids,med([("other",-10,-5,1,1,1,1)]))

    def test_ambiguous_overlapping_and_missing_end(self):
        ids=pd.Index(["a","b","c"],name=ID)
        r=med([("a",-200,-130,1,1,2,1),("a",-200,-130,2,1,2,1),
               ("a",-100,-20,3,2,3,2),("b",-200,-60,1,1,2,1),
               ("b",-100,-20,2,2,3,2),("c",-200,-170,1,1,1,1),
               ("c",-150,np.nan,2,1,4,1),("c",-100,-20,3,2,1,1)])
        _,s=panel.history(ids,r)
        self.assertTrue(s.seq_n_ordered_pairs.eq(0).all())
        self.assertTrue(s.seq_switch_fraction.isna().all())
        self.assertTrue(np.isnan(s.loc["a","seq_first_class_1"]))
        self.assertTrue(np.isnan(s.loc["c","seq_prior_duration"]))

    def test_training_only_and_grad(self):
        n=60
        tr=pd.DataFrame({"AGEGROUP":np.arange(n)%3,"x":np.arange(n),"constant":1.})
        q=pd.DataFrame({"AGEGROUP":[1,99],"x":[42.,999.],"constant":[2,9]},index=[100,101])
        a,b,names=model.design(tr,q)
        q2=q.copy();q2.loc[101,"x"]=-10000
        x,z,other=model.design(tr,q2)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b[0],z[0])
        self.assertEqual(names,other)
        self.assertNotIn("constant",names)
        with self.assertRaises(ValueError): model.design(tr,tr)
        with self.assertRaises(ValueError): model.design(tr.assign(PROGRESS=1),q.assign(PROGRESS=0))
        t=np.linspace(1,200,n);t[1]=t[0];e=np.arange(n)%4!=0
        risk=RiskSet(t,e,np.arange(n))
        err=check_grad(lambda beta:model.loss(beta,a,risk)[0],
                       lambda beta:model.loss(beta,a,risk)[1],np.full(a.shape[1],.03))
        self.assertLess(err,1e-5)

    def test_route_exact_registry(self):
        idx=pd.Index(list("abcd"),name=ID)
        base=pd.Series([.123456789,.25,.987654321,.6],index=idx)
        study=pd.Series([2,1,2,1],index=idx)
        head=pd.Series([.9,.1],index=idx[study.eq(1)])
        result=model.route(base,study,head)
        np.testing.assert_array_equal(base[study.eq(2)],result[study.eq(2)])
        np.testing.assert_array_equal(result[study.eq(1)],model.blend(base[study.eq(1)],head))
        with self.assertRaises(ValueError):model.route(base,study,head.iloc[:1])

    def test_gate_screen_only(self):
        f=pd.DataFrame([dict(zip(search.KEYS,key),**dict(zip(COLUMNS,[.64,.65,.64,.66,.6505,.653])))
                        for key in sorted(EXPECTED)])
        paired=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
            folds=15,wins=15,draws=2000) for s in search.SEEDS
            for c,g in (("v27_primary",.003),("unordered_blend",.0025))])
        domains=pd.DataFrame([dict(domain=f"{c}={v}",unordered=.60,sequence=.61,gain=.01)
                              for c in panel.DOMAINS for v in (0,1)])
        d=gate(f,paired,domains,True,2000,True)
        self.assertTrue(d["screen_ready"]);self.assertFalse(d["promote"])
        self.assertFalse(gate(f,paired,domains,True,2000,False)["screen_ready"])
        paired.loc[0,"lower"]=-.001
        self.assertFalse(gate(f,paired,domains,True,2000,True)["screen_ready"])
        with self.assertRaises(ValueError):gate(f.iloc[:-1],paired,domains,True,2000,True)

    def test_full_synthetic_screen(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d)
            p,records,_=fixture_records(root)
            history_fixture(root,p.index)
            raw,flags,views=panel.load(engine,root)
            # Feature construction is patient-local and cannot consume labels.
            self.assertTrue(raw[p.columns].equals(p))
            for x in views.values():
                self.assertFalse({ID,"STUDYTYPE","PROGRESSDAY","PROGRESS"}.intersection(x))
            self.assertGreater(views["sequence"].shape[1],views["unordered"].shape[1])
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            dest=root/"screen";dest.mkdir()
            result=evaluate(p,exact,flags,views,dest,2000)
            self.assertEqual(result["folds"],30);self.assertFalse(result["promote"])
            self.assertTrue(result["checks"]["repeatability"])
            self.assertTrue(result["checks"]["sequence_support"])
            self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),6)
            oof=pd.read_csv(dest/"oof.csv")
            self.assertEqual(len(oof),6*len(p))
            self.assertFalse(oof.duplicated(["split","seed",ID]).any())
            self.assertEqual(len(pd.read_csv(dest/"paired.csv")),10)
            # Query patients are structurally excluded from labels.
            with self.assertRaises(ValueError):model.fit(views,p,p.index[:3])


if __name__=="__main__":unittest.main()

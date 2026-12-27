"""Synthetic checks of pair probabilities, nested fit isolation and full screen."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from v20 import search
from v24.test_v24 import frame
from v27.test_v27 import fixture_records
from v28.__main__ import EXPECTED
from v31.panel import DOMAINS
from v33.test_v33 import ClinicalStub
from . import model,teacher
from .__main__ import COLUMNS,evaluate,gate


def data(n=120,seed=3434):
    rng=np.random.default_rng(seed)
    ids=pd.Index([str(i) for i in range(n)],name="USUBJID")
    x=pd.DataFrame(rng.normal(size=(n,9)),index=ids)
    event=100+rng.exponential(500*np.exp(-.5*x.iloc[:,0]))
    censor=100+rng.exponential(650,n)
    y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=np.minimum(event,censor),PROGRESS=(event<=censor).astype(int)),index=ids)
    return x,y


class V34Tests(unittest.TestCase):
    def test_censor_conditioning_and_tail(self):
        f=dict(times=np.array([150.,200.,300.]),hazard=np.array([.2,.5,1.]),
               beta=np.zeros(1),offset=0.)
        grid=f["times"]
        c=np.array([200.,350.,100.])
        m=teacher.censored_mass(f,np.zeros((3,1)),c,grid)
        np.testing.assert_allclose(m[0],[0,0,1-np.exp(-.5),np.exp(-.5)],atol=1e-12)
        np.testing.assert_array_equal(m[1],[0,0,0,1])
        np.testing.assert_allclose(m[2],[1-np.exp(-.2),np.exp(-.2)-np.exp(-.5),
                                         np.exp(-.5)-np.exp(-1),np.exp(-1)])
        p=teacher.probability(np.array([[.5,.2,.3],[.1,.4,.5],[0,0,1],[0,0,1]]))
        self.assertAlmostEqual(p[0,1],.69)
        self.assertAlmostEqual(p[1,0],.31)
        self.assertEqual(p[2,3],.5)
        np.testing.assert_allclose(p+p.T,1,atol=1e-12)

    def test_km_left_and_disjoint_pairs(self):
        t=np.array([100.,180.,180.,220.,400.]);e=np.array([0,0,1,0,1])
        np.testing.assert_allclose(model.censor_survival_left(t,e,np.array([100.,180.,181.,400.])),
                                   [1,.8,.6,.3])
        y=pd.DataFrame(dict(STUDYTYPE=2,PROGRESSDAY=[120.,180.,250.,300.,400.,500.],
                            PROGRESS=[0,1,0,1,0,1]))
        mass=np.eye(6)
        # Same-inner pairs only; event ordering of 1 vs 0 is unknown in
        # observed data, 1 vs 2 is known, and both known events excluded.
        membership=np.array([0,0,1,1,2,2])
        hard,soft,info=model.complete_pairs(y,mass,membership)
        si,sj,sp,sc,s=soft
        self.assertTrue(len(si)>0)
        self.assertTrue((membership[si]==membership[sj]).all())
        self.assertTrue(((y.PROGRESS.to_numpy()[si]==0)|(y.PROGRESS.to_numpy()[sj]==0)).all())
        h={tuple(sorted(z)) for z in zip(*hard[:2])}
        self.assertFalse(h.intersection(zip(si,sj)))
        self.assertTrue((sp==1).all())
        self.assertTrue((sc==1).all())
        self.assertLessEqual(s,model.MAX_SOFT_MASS)
        self.assertLessEqual(info["max_ipcw"],model.IPCW_CAP)
        h,soft,detail=model.complete_pairs(y,np.tile([0,0,1.],(len(y),1)),membership)
        self.assertEqual(detail["confident_soft_pairs"],0)
        self.assertEqual(soft[-1],0.)

    def test_inner_pair_members_excluded_and_mass_support(self):
        x,y=data()
        calls=[]
        orig=teacher.prepare
        def trace(m,tr,te):
            calls.append((tr.index.copy(),te.index.copy()))
            return orig(m,tr,te)
        with threadpool_limits(limits=1),patch.object(teacher,"prepare",side_effect=trace):
            mass,which,info=teacher.crossfit(ClinicalStub,x,y)
        self.assertEqual(len(calls),3)
        grid=np.unique(y.PROGRESSDAY[(y.PROGRESS==1)&(y.PROGRESSDAY<=info["horizon"])])
        for n,(a,b) in enumerate(calls):
            self.assertFalse(len(a.intersection(b)))
            self.assertEqual(set(a).union(b),set(y.index))
            self.assertEqual(set(b),set(y.index[which==n]))
        t,e=teacher.validate_labels(y)
        self.assertTrue(np.allclose(mass.sum(1),1))
        self.assertFalse((mass[e==0,:-1][grid[None,:]<=t[e==0,None]]>1e-10).any())
        for i in np.flatnonzero(e):
            ix=np.searchsorted(grid,t[i],side="left")
            self.assertEqual(mass[i,ix],1.)
        _,soft,detail=model.complete_pairs(y,mass,which)
        self.assertTrue((which[soft[0]]==which[soft[1]]).all())
        self.assertGreater(detail["confident_soft_pairs"],0)
        self.assertLessEqual(detail["same_inner_unresolved_pairs"],detail["incomparable_pairs"])

    def test_gradient_and_exact_hard_limit(self):
        from probit_tuning import fit_kernel_arrays
        rng=np.random.default_rng(34)
        factor=rng.normal(size=(7,7));coef=rng.normal(size=7)
        i=np.array([0,1,2,3]);j=np.array([4,5,6,0])
        p=np.array([1.,.3,.8,0.]);w=np.ones(4)/4
        err=check_grad(lambda z:model.loss_grad(z,factor,i,j,p,w)[0],
                       lambda z:model.loss_grad(z,factor,i,j,p,w)[1],coef)
        self.assertLess(err,1e-5)
        x,y=data(75)
        a=x.iloc[:60].to_numpy();b=x.iloc[60:].to_numpy()
        y=y.iloc[:60];ids=x.index[60:]
        i,j=search.pairs(y)
        t=y.PROGRESSDAY.to_numpy()
        gap=np.maximum(np.log(t[j]/t[i]),1e-3)
        empty=np.array([],int);ef=np.array([],float)
        with threadpool_limits(limits=1):
            orig=fit_kernel_arrays(a,y,b,ids,[model.RIDGE])[model.RIDGE]
            z,_=model.reweighted_kernels(a,b,y,ids,(i,j,gap,np.ones(len(i))),
                                          (empty,empty,ef,ef,0.))
        for key in z:
            np.testing.assert_allclose(z[key],orig,rtol=1e-9,atol=1e-9)

    def test_gate_requires_soft_increment_and_paired_bounds(self):
        scores={c:.64 for c in COLUMNS}
        scores.update(v27_primary=.65,ipcw_corrected=.6505,v34_primary=.652,
                      kernel_control=.64,kernel_ipcw=.641,kernel_soft=.65)
        f=pd.DataFrame([dict(zip(search.KEYS,k),confident_soft_pairs=100,soft_mass=.1,**scores)
                        for k in sorted(EXPECTED)])
        b=pd.DataFrame([dict(split=s,baseline=c,gain=g,lower=.0001,upper=.01,
            folds=15,wins=15,draws=2000) for s in search.SEEDS
            for c,g in (("v27_primary",.002),("ipcw_corrected",.0015))])
        d=pd.DataFrame([dict(domain=f"{k}={v}",confident_soft_pairs=100,soft_mass=.1,
                             gain_over_ipcw=.009,gain_over_control=.01,
                             **{s:scores[s] for s in model.SCORES}) for k in DOMAINS for v in (0,1)])
        r=gate(f,b,d,True,"screen",2000)
        self.assertTrue(r["screen_ready"]);self.assertFalse(r["promote"])
        f.loc[0,"confident_soft_pairs"]=0
        self.assertFalse(gate(f,b,d,True,"screen",2000)["screen_ready"])
        f.loc[0,"confident_soft_pairs"]=100
        b.loc[0,"lower"]=-.001
        self.assertFalse(gate(f,b,d,True,"screen",2000)["screen_ready"])
        b.loc[0,"gain"]=.01
        with self.assertRaises(ValueError):
            gate(f,b,d,True,"screen",2000)

    def test_full_synthetic_screen(self):
        with tempfile.TemporaryDirectory() as d,threadpool_limits(limits=1):
            root=Path(d);p,records,_=fixture_records(root)
            rng=np.random.default_rng(340)
            x=pd.DataFrame(rng.normal(size=(len(p),8)),index=p.index)
            flags=pd.DataFrame({c:rng.random(len(p))<.5 for c in DOMAINS},index=p.index)
            exact=[(b,frame(b.frame.index)) for b,_ in records]
            for mode,n,domains,paired in (("smoke",2,0,0),("screen",30,6,4)):
                dest=root/mode;dest.mkdir()
                r=evaluate(ClinicalStub,p,exact,flags,x,dest,mode,2000)
                self.assertEqual(r["folds"],n)
                self.assertFalse(r["promote"])
                self.assertTrue(r["checks"]["repeatability"])
                self.assertEqual(len(pd.read_csv(dest/"domain_holdouts.csv")),domains)
                self.assertEqual(len(pd.read_csv(dest/"paired.csv")),paired)
                self.assertEqual(len(pd.read_csv(dest/"head_paired.csv")),paired)
                oof=pd.read_csv(dest/"oof.csv")
                self.assertFalse(oof.duplicated(["split","seed","USUBJID"]).any())
                if mode=="screen":
                    self.assertEqual(len(oof),len(p)*6)


if __name__=="__main__":
    unittest.main()

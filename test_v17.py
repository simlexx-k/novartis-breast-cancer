import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID,VISITS,HISTORY
from v17 import route
from v17_compare import choose,load_blocks,recipes
from v17_notebook import execute,notebook

FAKE = """
from types import SimpleNamespace
import numpy as np
import pandas as pd
torch = SimpleNamespace(set_num_threads=lambda n:None)
CatBoostRegressor = object
def build_features_v3(base,tabs):
    assert 'PROGRESS' not in base and 'PROGRESSDAY' not in base
    return base.set_index('USUBJID')[['p_high_grade','p_pr_neg','e_ECOG_last','p_recurrent_logdx']]
def select_usable_c3(x): return list(x)
def rank01(x): return pd.Series(np.asarray(x)).rank(pct=True).to_numpy()
probit_rank = rank01
class M:
    def __init__(self,**kw): pass
    def fit(self,x,t,e): return self
    def predict(self,x): return x.p_recurrent_logdx.to_numpy()
Poly2KernelPairwise = SplinePairwise = PairwiseElasticNet = CoxRidge = MultiScaleCatAFT = M
"""


class V17Tests(unittest.TestCase):
    def test_routing(self):
        f = pd.DataFrame(dict(probit=[0,9,1,8],gate=[1,9,0,8],
                              sequence=[0,9,1,8],interaction=[0,8,1,9]))
        study = pd.Series([1,2,1,2])
        np.testing.assert_allclose(route(f,study,1,1),[1,.5,.5,1])
        np.testing.assert_allclose(route(f,study,0,0),[.5,1,1,.5])
        self.assertTrue(route(f.iloc[:1],study.iloc[:1],0,0).eq(1).all())
        self.assertTrue(recipes(f).trial_50.eq((f.probit+f.gate)/2).all())

    def test_repeat_does_not_select(self):
        f = pd.DataFrame(dict(probit=[0,0],gate=[0,0],sequence=[0,1],interaction=[1,0]),
                         index=["original","repeat"])
        d = recipes(pd.DataFrame(dict(probit=[.6,.6],gate=[.7,.5],sequence=[0,0],interaction=[1,1])))
        self.assertEqual(choose(recipes(f),d),dict(registry=1.,trial=0.))
        f.loc["repeat"] = 10
        self.assertEqual(choose(recipes(f),d),dict(registry=1.,trial=0.))

    def test_stale_oof(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"oof.csv"
            path.write_text("USUBJID,split,seed,fold\na,original,42,1\na,original,42,1\n")
            with self.assertRaises(ValueError):
                list(load_blocks(path,pd.DataFrame(index=["a"]),[("original",42,1,[],[0])]))

    def test_offline_cells(self):
        book = notebook(dict(registry=.5,trial=.75),FAKE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"data/raw"
            for split,n in [("train",120),("test",6)]:
                (root/split).mkdir(parents=True)
                k = np.arange(n)
                ids = [split+str(i) for i in k]
                p = pd.DataFrame(dict(USUBJID=ids,STUDYTYPE=2 if split=="train" else 1+k%2,
                                    THERAPY2=k%3,METALOC1=k%2,p_high_grade=k%3,p_pr_neg=k%2,
                                    e_ECOG_last=k%4,p_recurrent_logdx=k))
                if split=="train":
                    p["PROGRESS"],p["PROGRESSDAY"] = k%2,110+k
                p.to_csv(root/f"{split}.csv",index=False)
                for key in (*VISITS,*HISTORY):
                    cols = [ID,VISITS[key][0]] if key in VISITS else [ID]
                    if key=="PriorMED":
                        cols += ["PTMEDSTARTDAY","PTMEDENDDAY","PTMEDNAM","PTMEDREAS","PTMEDBRESP"]
                    pd.DataFrame(columns=cols).to_csv(root/split/f"{key}.csv",index=False)
            pd.DataFrame({ID:ids[::-1],"prediction":0}).to_csv(root/"sample_submission.csv",index=False)
            execute(json.loads(json.dumps(book)),tmp)
            result = pd.read_csv(Path(tmp)/"submission.csv")
            self.assertEqual(list(result[ID]),ids[::-1])
            self.assertTrue(result.prediction.between(0,1).all())

    def test_matched_grid(self):
        import io
        from contextlib import redirect_stdout
        from v17_compare import compare, folds, holdouts, train_proxy, trial_slice
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root/"train").mkdir()
            rng = np.random.default_rng(1701)
            k = np.arange(240)
            ids = np.array([f"p{i}" for i in k])
            p = pd.DataFrame(dict(USUBJID=ids,STUDYTYPE=2,THERAPY2=k%3==0,
                                  PROGRESSDAY=100+6*k,PROGRESS=k%2)).set_index(ID)
            p["THERAPY2"] = p.THERAPY2.astype(int)
            p.to_csv(root/"train.csv")
            for key,(day,_) in VISITS.items():
                selected = ids[k%5<3] if key.startswith("QS") else ids if key=="ECOG" else ids[k%7<4]
                pd.DataFrame({ID:np.repeat(selected,3),day:np.tile([0,30,60],len(selected)),
                              "ECOG":0}).to_csv(root/"train"/f"{key}.csv",index=False)
            sub = trial_slice(root,p)
            self.assertEqual(len(sub),80)
            self.assertTrue(sub.loc[sub.PROGRESSDAY.eq(1155),"PROGRESS"].eq(0).all())
            jobs = [(s,150,i,a,b) for i,(s,a,b) in enumerate(holdouts(train_proxy(root,p)),1)]
            for label,run in [("full",folds(p)),("domains",jobs)]:
                (root/label).mkdir()
                rows = []
                for s,n,i,a,b in run:
                    rows.append(pd.DataFrame(rng.random((len(b),4)),index=p.index[b],
                              columns=["probit","sequence","interaction","gate"]).assign(split=s,seed=n,fold=i))
                pd.concat(rows).to_csv(root/label/"oof.csv")
            compare(root,root,50,root)
            self.assertEqual(len(pd.read_csv(root/"folds.csv")),36)
            self.assertEqual(len(pd.read_csv(root/"disagreement.csv")),72)
            self.assertEqual(len(pd.read_csv(root/"paired.csv")),18)

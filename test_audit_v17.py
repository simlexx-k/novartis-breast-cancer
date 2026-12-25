import tempfile
from pathlib import Path
from features import ID, VISITS
import unittest
import numpy as np
import pandas as pd
from audit_v17 import evaluate, replay


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.n = pd.Series([0,1,2,3,5])
        self.f = pd.DataFrame(dict(probit=[.1,.2,.3,.4,.5],sequence=[.8]*5,
                                   interaction=[.2]*5,gate=[.1,.2,.3,.4,.5]))

    def test_fixed_is_distinct_from_adaptive(self):
        r = replay(self.f,self.n,"probit")
        np.testing.assert_allclose(r.two_tail,[.1,.2,.8,.5,.575])
        np.testing.assert_allclose(r.registry50,.5)
        np.testing.assert_allclose(r.gate,r.probit)

    def test_inconsistent_artifact(self):
        with self.assertRaises(ValueError):
            replay(self.f,self.n,"two_tail")

    def test_decomposition(self):
        y = pd.DataFrame(dict(PROGRESSDAY=[101,102,103,104,105],PROGRESS=[1,1,1,1,0]))
        rows = list(evaluate(y,replay(self.f,self.n,"probit"),self.n))
        self.assertEqual(sum(r["pairs"] for r in rows[1:]),rows[0]["pairs"])
        self.assertEqual(sum(r["net_credit"] for r in rows[1:]),rows[0]["net_credit"])

    def test_replay_all_splits(self):
        import io
        from contextlib import redirect_stdout
        from v17_compare import folds, holdouts, train_proxy, trial_slice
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
            p["METALOC1"] = k%2
            p.to_csv(root/"train.csv")
            pd.DataFrame({"USUBJID":ids,"PTMEDSTARTDAY":-20,"PTMEDENDDAY":-5,
                          "PTMEDNAM":1,"PTMEDREAS":1,"PTMEDBRESP":4}).to_csv(
                          root/"train/PriorMED.csv",index=False)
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
                oof = pd.concat(rows)
                oof["gate"] = oof.probit
                oof.to_csv(root/label/"oof.csv")
                oof[["split","seed","fold"]].drop_duplicates().assign(
                    group="all",chosen_gate="probit").to_csv(root/label/"selection.csv",index=False)
            from audit_v17 import run
            result = run(root,root,root/"out")
            self.assertEqual(len(result),10)
            self.assertTrue(result.tail_gain.eq(0).all())

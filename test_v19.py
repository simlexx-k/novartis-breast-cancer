import contextlib
import io
import hashlib
from unittest.mock import patch
import v19_replay
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from build_v19 import notebook
from features import ID, VISITS, HISTORY
from test_v17 import FAKE
from v17_notebook import execute
from v19 import replay_cache, PRIOR_CODE, choose, evaluate_terms, report
from v19_capture import fold_source, capture, combine
from v19_inference import GRID, route_v19
from v19_replay import write_fold
from v19_time import estimate, risk_sets, objective


class V19Tests(unittest.TestCase):
    def test_terms(self):
        script = """
import pandas as pd
import numpy as np
ID = 'USUBJID'
if True:
    test = pd.DataFrame({ID:list('abc')})
    idx2 = np.arange(3)
    t2s = dict(a=[4,4,1], b=[0,1,2])
    W_T2 = dict(a=.75,b=.25)
    pred = np.array([2/3,1,1/3])
    pred_map = pd.Series(pred, index=test[ID].values)
    pred_map.rename('prediction').to_csv(OUTPUT,index_label=ID)
"""
        weights = dict(a=.75,b=.25)
        ids = pd.Index(list("abc"))
        with tempfile.TemporaryDirectory() as tmp:
            script = script.replace("OUTPUT",repr(tmp+"/out.csv"))
            f = capture(script,weights,ids,tmp+"/out.csv")
            with self.assertRaises(ValueError):
                capture(script.replace("2/3,1","1,2/3"),weights,ids,tmp+"/out.csv")
            old = pd.DataFrame(dict(sequence=[1,2,3],interaction=[2,1,3]),index=ids)
            scores = evaluate_terms(f,weights,old)
            self.assertTrue(scores.blend_0.equals(f.reference))
            self.assertTrue(scores.omit_a.equals(f.b.rank(pct=True)))
            self.assertTrue(scores.omit_b.equals(combine(f,weights,"b")))
            y = pd.DataFrame(dict(PROGRESSDAY=[130,410,410],PROGRESS=[1,1,0]),index=ids)
            with contextlib.redirect_stdout(io.StringIO()):
                report(y,[(("original",1,1),scores)],Path(tmp),False,100)
            self.assertTrue((Path(tmp)/"ablation.csv").exists())

    def test_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train").mkdir()
            folder = root/"fold"
            folder.mkdir()
            ids = pd.Index(["01","02"],name=ID)
            pd.DataFrame(dict(PROGRESS=[1,0],PROGRESSDAY=[120,130]),index=ids).to_csv(root/"train.csv")
            for key in (*VISITS,*HISTORY):
                pd.DataFrame({ID:ids}).to_csv(root/"train"/f"{key}.csv",index=False)
            write_fold(folder,root,ids[:1],ids[1:])
            self.assertEqual(list(pd.read_csv(folder/"test.csv")),[ID])
            self.assertEqual(pd.read_csv(folder/"test/VS.csv",dtype=str)[ID].tolist(),["02"])
            with self.assertRaises(ValueError):
                write_fold(folder,root,ids,ids[:1])

    def test_fold_threshold(self):
        check = '    assert c_dh > 0.635, f"C3_DiscreteHaz check failed: {c_dh}"'
        source = 'if True:\n'+check+'\n    assert other'
        env = dict(np=np,c_dh=0.6327799002499257,other=True)
        with self.assertRaises(AssertionError):
            exec(source,env)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            exec(fold_source(source),env)
        self.assertIn("0.6327799",log.getvalue())
        with self.assertRaises(AssertionError):
            exec(fold_source(source),dict(env,c_dh=.7,other=False))
        for invalid in [np.nan,np.inf,-.01,1.01]:
            with self.assertRaises(ValueError):
                exec(fold_source(source),dict(env,c_dh=invalid))
        with self.assertRaises(ValueError):
            fold_source(source.replace("0.635","0.630"))

    def test_import_cache(self):
        from v16_experiment import fingerprint
        with tempfile.TemporaryDirectory() as tmp, patch("v16_experiment.version",return_value="1"):
            root = Path(tmp)
            (root/"train.csv").write_text("original")
            legacy = root/fingerprint(root,"test",prior_code=PRIOR_CODE)
            legacy.mkdir()
            name = "a"*64+".csv"
            (legacy/name).write_text("saved")
            (legacy/"failed.log").write_text("error")
            current = replay_cache(root,root,"test")
            self.assertEqual((current/name).read_text(),"saved")
            self.assertFalse((current/"failed.log").exists())
            (root/"train.csv").write_text("changed")
            self.assertFalse((replay_cache(root,root,"test")/name).exists())

    def test_worker_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train").mkdir()
            ids = pd.Index(["a","b","c"],name=ID)
            pd.DataFrame(dict(PROGRESS=[1,0,1],PROGRESSDAY=[120,130,140]),index=ids).to_csv(root/"train.csv")
            for key in (*VISITS,*HISTORY):
                pd.DataFrame({ID:ids}).to_csv(root/"train"/f"{key}.csv",index=False)
            src = root/"fake.py"
            src.write_text("""
import os
import numpy as np
import pandas as pd
ID = "USUBJID"
from pathlib import Path
def find_data_root():
    raise FileNotFoundError("Cannot locate novartis-breastcancer data directory.")
ROOT = find_data_root()
if __name__=="__main__":
    c_dh = 0.6327799002499257
    assert c_dh > 0.635, f"C3_DiscreteHaz check failed: {c_dh}"
    assert ROOT == Path(os.environ["NBC_DATA"]) == Path.cwd()
    assert (ROOT/"train.csv").is_file() and (ROOT/"sample_submission.csv").is_file()
    test = pd.read_csv(ROOT/"test.csv")
    assert "PROGRESS" not in test
    t2s, W_T2, idx2 = dict(a=[0,1]),dict(a=1.),np.arange(2)
    pred = np.array([.5,1.])
    pred_map = pd.Series(pred, index=test[ID].values)
    pred_map.rename("prediction").to_csv("submission.csv",index_label=ID)
""")
            with patch.multiple(v19_replay,ROOT=root,SOURCE=src,SOURCE_SHA=hashlib.sha256(src.read_bytes()).hexdigest()):
                args = ids[:1],ids[1:],root/"cache",dict(a=1.)
                first = v19_replay.replay(*args)
                src.unlink()
                self.assertTrue(first.equals(v19_replay.replay(*args)))

    def test_choice_and_trial(self):
        grid = {f"blend_{w}":.6 for w in GRID}
        self.assertEqual(choose(grid),0)
        grid["blend_10"] = .61
        self.assertEqual(choose(grid),10)
        study = pd.Series([1,2,2,1])
        base = pd.Series([.123,1.,.5,.8])
        out = route_v19(base,1-base,study[::-1],10)
        np.testing.assert_allclose(out,[.123,.95,.55,.8])
        with self.assertRaises(ValueError):
            route_v19(base,base.iloc[:2],study,10)

    def test_cox(self):
        y = pd.DataFrame(dict(PROGRESSDAY=[100,365,365,401,700],PROGRESS=[1,1,0,1,0]))
        x = np.array([[1.],[2.],[4.],[1.],[3.]])
        sets = list(risk_sets(y,x,[0]))
        self.assertEqual(sets[0][2].tolist(),[4,3])
        self.assertEqual(sets[1][2].tolist(),[1])
        fun = lambda w: objective(w,sets,np.ones(2))
        self.assertLess(check_grad(lambda w:fun(w)[0],lambda w:fun(w)[1],np.array([.2,-.1])),1e-5)
        frame = pd.DataFrame(x,columns=["sites"])
        query = pd.DataFrame({"sites":[1.,3.]},index=[6,7])
        for dynamic in (True,False):
            risk = estimate(y,frame,query,dynamic)
            self.assertGreater(risk[0],risk[1])
            with self.assertRaises(ValueError):
                estimate(y,frame,frame,dynamic)

    def test_offline(self):
        book = notebook("pass",FAKE,10)
        book["cells"][2:4] = [dict(cell_type="code",source=[
            'import shutil\nshutil.copy(root/"sample_submission.csv","submission.csv")'])]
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
            execute(book,tmp)
            out = pd.read_csv(Path(tmp)/"submission.csv").set_index(ID)
            self.assertEqual(out.index.tolist(),ids[::-1])
            self.assertTrue(out.loc[ids[::2]].prediction.eq(0).all())
            self.assertTrue(out.loc[ids[1::2]].prediction.gt(0).all())

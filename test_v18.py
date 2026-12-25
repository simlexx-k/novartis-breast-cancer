import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, VISITS, HISTORY
from test_v17 import FAKE
from v17_notebook import notebook
from build_v18 import book_a, book_b, check_a, execute
from v18a import isolate
from v18b_runner import check_bundle, run_reference, validate_output


class V18Tests(unittest.TestCase):
    def test_isolated_trial_and_ties(self):
        s = pd.Series([1,2,1,2,1])
        base = pd.Series([.125,.8,.125,.2,.95])
        reg = pd.DataFrame(dict(sequence=[.2,.7],interaction=[.1,.6]),index=[1,3])
        out = isolate(base,s,reg)
        np.testing.assert_array_equal(out[s==1],base[s==1])
        np.testing.assert_allclose(out[s==2],[.5,1.])
        with self.assertRaises(ValueError):
            isolate(base,s,reg.iloc[::-1])
        self.assertTrue(isolate(base,s*0+1,reg.iloc[:0]).equals(base))

    def test_offline_cells(self):
        book = book_a(FAKE)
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
            check_a(book,FAKE,root.parent)
            execute(notebook({"registry":.5, "trial":1.},FAKE),tmp)
            v17 = pd.read_csv(Path(tmp)/"submission.csv").set_index(ID)
            reg = ids[::2]
            np.testing.assert_array_equal(result.set_index(ID).loc[reg].prediction,
                                          v17.loc[reg].prediction)

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"survivalpfn-inference"/"survivalpfn"
            src.mkdir(parents=True)
            (src/"a.py").write_bytes(b"foo")
            (root/"survivalpfn_v0.1.pt").write_bytes(b"bar")
            check_bundle(root,hashlib.sha256(b"bar").hexdigest(),hashlib.sha256(b"foo").hexdigest())
            with self.assertRaises(ValueError):
                check_bundle(root,"wrong","wrong")

    def test_reference_child(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cp = root/"survivalpfn_v0.1.pt"
            cp.write_text("fixture")
            pd.DataFrame({ID:["p","q"],"STUDYTYPE":[2,1]}).to_csv(root/"test.csv",index=False)
            pd.DataFrame({ID:["p","q"],"prediction":[.2,.8]}).to_csv(root/"sample_submission.csv",index=False)
            code = "import shutil\nshutil.copyfile('sample_submission.csv','submission.csv')\n"
            try:
                os.chdir(root)
                with self.assertRaises(RuntimeError):
                    run_reference(code,hashlib.sha256(code.encode()).hexdigest(),root,cp)
                self.assertFalse(Path("submission.csv").exists())
                code += "from pathlib import Path\nPath('survivalpfn_v0.1.pt').read_bytes()\n"
                sha = hashlib.sha256(code.encode()).hexdigest()
                book = book_b(code,sha)
                self.assertIn(repr(code),"".join(book["cells"][3]["source"]))
                run_reference(code,sha,root,cp)
                self.assertTrue(validate_output(root,Path("submission.csv")))
                with self.assertRaises(FileExistsError):
                    run_reference(code,sha,root,cp)
                with self.assertRaises(ValueError):
                    run_reference(code,"bad",root,cp)
            finally:
                os.chdir(previous)

    def test_landmark_exclusions(self):
        from v18c import evaluate
        y = pd.DataFrame(dict(PROGRESSDAY=[200,365,450,480,700,900],PROGRESS=[1,0,1,1,0,1],
                              HISTGRAD=[1,2,3,1,99,2],METALOC1=[1,0,1,1,0,1]))
        frame = pd.DataFrame({k:-y.PROGRESSDAY for k in ["probit","sequence","interaction"]})
        rows = {(r["day"],r["signal"]):r for r in evaluate(y,frame)}
        self.assertEqual(rows[365,"grade3"]["at_risk"],4)
        self.assertEqual(rows[365,"grade3"]["known"],3)
        self.assertEqual(rows[365,"grade3"]["marker_order"],1)
        self.assertEqual(rows[365,"site_count"]["registry_gain"],0)
        self.assertNotIn((730,"grade3"),rows)

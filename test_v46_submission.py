import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import build_v18
import v46_submission as sub
from v20 import search
from v20.inference import MEMBERS
from v24 import runtime as capture
from v27 import runtime as trial
from v45 import __main__ as prior
from v46 import replay

ID="USUBJID"
W=dict(zip(MEMBERS,[.39,.20,.19,.10,.05,.03,.04]))


class V46SubmissionTests(unittest.TestCase):
    def test_frozen_runtime(self):
        env={}
        exec(sub.runtime_source(),env)
        idx=pd.Index(["a","b","c","d"],name=ID)
        reference=pd.Series([.65,.25,.3,.9],idx,name="prediction")
        study=pd.Series([1,2,2,2],idx)
        f=pd.DataFrame({"registry":[.2,.9,.8],"only_Compact_IPCW_P":[.9,.2,.8]},index=idx[1:])
        pd.testing.assert_series_equal(env["route"](reference,study,f),prior.route(reference,study,f))

    def test_no_refit_missing_or_changed_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp); signature="a"*64
            writer=replay.Cache(path,signature)
            meta={"test":1}
            ids=pd.Index(["a","b"],name=ID)
            reader=sub.ReadOnlyCache(path,signature)
            with self.assertRaises(FileNotFoundError):
                reader.load("registry",meta,ids,["registry"])
            self.assertFalse((path/"registry").exists())
            f=pd.DataFrame({"registry":[.5,1.]},index=ids)
            writer.save("registry",meta,f)
            pd.testing.assert_frame_equal(f,reader.load("registry",meta,ids,["registry"]))
            writer.paths("registry",meta)[0].write_text("tampered")
            with self.assertRaises(ValueError):
                reader.load("registry",meta,ids,["registry"])
            with self.assertRaises(RuntimeError):
                reader.save("registry",meta,f)

    def test_reports_allow_hit_flag_only(self):
        reports={k:pd.DataFrame({"reference_cache":[True],"score":[.72]}) for k in sub.REPORTS}
        with tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)
            for k,f in reports.items():
                f.assign(reference_cache=False).to_csv(dst/k,index=False)
            manifest={"output_sha256":{k:search.digest(dst/k) for k in reports}}
            sub.compare_reports(dst,manifest,reports)
            changed=dict(reports)
            changed["summary.csv"]=reports["summary.csv"].assign(score=.73)
            with self.assertRaises(AssertionError):
                sub.compare_reports(dst,manifest,changed)
            (dst/"summary.csv").write_text("changed")
            with self.assertRaises(ValueError):
                sub.compare_reports(dst,manifest,reports)
        self.assertTrue(sub.same({"a":.72000000000001},{"a":.72}))
        self.assertFalse(sub.same({"a":True},{"a":1}))

    def test_dual_hook(self):
        from v24 import instrument as t
        from v20 import build as r
        script="def f():\n"+t.MARKER+"\n    return pred_map\n"
        def insert(h): return script.replace(t.MARKER,h+t.MARKER)
        with patch.object(t,"capture_source",return_value=insert("    print('trial')\n")), \
             patch.object(r,"instrument",return_value=insert("    print('registry')\n")):
            result=sub.dual_capture(script)
        self.assertEqual(result,insert("    print('trial')\n    print('registry')\n"))

    def test_generated_cells_mixed_and_single_cohorts(self):
        for ns1,ns2 in [(3,4),(0,4),(3,0),(1,1)]:
            with self.subTest(n_trial=ns1,n_registry=ns2), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); old=Path.cwd()
                try:
                    os.chdir(root)
                    t=pd.Index([f"t{k}" for k in range(ns1)],name=ID)
                    r=pd.Index([f"r{k}" for k in range(ns2)],name=ID)
                    allids=t.append(r)
                    study=pd.Series([1]*ns1+[2]*ns2,allids,name="STUDYTYPE")
                    study.to_csv("test.csv")
                    pd.DataFrame({ID:["train"]}).to_csv("train.csv",index=False)
                    sample=pd.DataFrame({ID:allids[::-1],"prediction":0.})
                    sample.to_csv("sample_submission.csv",index=False)
                    tf=pd.DataFrame(index=t,columns=capture.FIELDS,dtype=float)
                    for k,col in enumerate(capture.FIELDS):
                        tf[col]=capture.rank(np.roll(np.arange(ns1,dtype=float),k))
                    tf[capture.DAY]=capture.original_day(tf)
                    tf["reference"]=capture.combine(tf)
                    rf=pd.DataFrame({k:capture.rank(np.roll(np.arange(ns2,dtype=float),i))
                                     for i,k in enumerate(W)},index=r)
                    rr=pd.Series(capture.rank(sum(w*capture.rank(rf[k]) for k,w in W.items())),index=r)
                    rf.to_csv("fixture-reg.csv"); tf.to_csv("fixture-trial.csv")
                    ref=pd.concat([tf.reference,rr]).rename("prediction")
                    ref.to_csv("fixture-ref.csv")
                    a_scores=pd.Series(capture.rank(np.arange(len(allids))[::-1]),allids,name="prediction")
                    a_scores.to_csv("fixture-v18a.csv")
                    # Mock only expensive model-running cells; all generated
                    # validation/routing/output cells execute in shared namespace.
                    def fake_b(*_):
                        return build_v18.assemble("fixture",["from pathlib import Path\nimport shutil\nroot=Path('.')\n"
                            "shutil.copyfile('fixture-ref.csv','submission.csv')\n"
                            "shutil.copyfile('fixture-reg.csv','v20_terms.csv')\n"
                            "shutil.copyfile('fixture-trial.csv','v24_trial_terms.csv')"])
                    def fake_a(*_):
                        return build_v18.assemble("fixture",["import shutil\nmodule=None\n"
                            "def route(*args): raise RuntimeError('collision')\n"
                            "def submit_a(root,module,path):\n    shutil.copyfile('fixture-v18a.csv',path)\n"
                            "    open('v18a-called','w').close()",
                            'submit_a(root,module,"submission.csv")'])
                    with patch.object(sub,"dual_capture",return_value="pass"), \
                         patch.object(build_v18,"book_b",side_effect=fake_b), \
                         patch.object(build_v18,"book_a",side_effect=fake_a):
                        book=sub.notebook("","",W)
                    env={"__name__":"__main__"}
                    for c in sub.cells(book):
                        exec(compile(c,"kernel-cell","exec"),env)
                    baseline=trial.route(ref,study,tf)
                    terms=rf.add_prefix("only_").assign(registry=a_scores.loc[r])
                    expected=prior.route(baseline,study,terms).loc[sample[ID]].rename("prediction")
                    got=pd.read_csv("submission.csv",dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
                    pd.testing.assert_series_equal(got,expected)
                    pd.testing.assert_series_equal(got.loc[t],baseline.loc[t])
                    self.assertEqual(Path("v18a-called").exists(),bool(ns2))
                    self.assertFalse(Path("v20_terms.csv").exists())
                    self.assertFalse(Path("v24_trial_terms.csv").exists())
                finally:
                    os.chdir(old)

    def test_metadata(self):
        m=sub.metadata("simonkosgei")
        self.assertEqual(m["id"],"simonkosgei/novartis-v46")
        self.assertEqual(m["code_file"],sub.BOOK)
        self.assertEqual(m["enable_gpu"],"false")
        with self.assertRaises(ValueError):
            sub.metadata("bad/user")


if __name__=="__main__":
    unittest.main()

"""Build the fixed V21 registry correction; trial remains the pinned V18B run."""
import argparse
import json
from pathlib import Path

from v20.search import digest, REFERENCE_SHA
from .__main__ import PROTOCOL, source_hashes, DEFAULT_OOF, DEFAULT_CHOICE
from .ranker import PRIMARY_WEIGHT


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source):
    from build_v18 import assemble, book_b
    import hashlib
    if hashlib.sha256(source.encode()).hexdigest()!=REFERENCE_SHA:
        raise ValueError("Unreviewed V13 reference")
    parts = code(book_b(source,REFERENCE_SHA))
    for name in ("panel","ranker"):
        body = Path(__file__).with_name(name+".py").read_text()
        # Avoid V20's old notebook namespace collision.
        parts.append("from types import ModuleType as V21ModuleType\n"
                     f"v21_{name} = V21ModuleType('v21_{name}')\n"
                     f"exec(compile({body!r}, 'v21_{name}.py', 'exec'), v21_{name}.__dict__)\n")
    parts.append("""
import tempfile
import pandas as pd
from pathlib import Path
v21_id = v21_panel.ID
v21_ref = pd.read_csv("submission.csv",dtype={v21_id:str},converters={"prediction":float}).set_index(v21_id).prediction
Path("submission.csv").unlink()
v21_p,v21_flags,_,v21_train = v21_panel.load_views(root,"train")
v21_q,_,_,v21_test = v21_panel.load_views(root,"test")
if len(v21_p.index.intersection(v21_q.index)):
    raise ValueError("Train and test IDs overlap")
v21_reg = v21_q.index[v21_q.STUDYTYPE.eq(2)]
v21_candidate = pd.Series(index=v21_reg,dtype=float)
if len(v21_reg):
    v21_pred,v21_info = v21_ranker.fit_models(v21_p,v21_train,
        {k:f.loc[v21_reg] for k,f in v21_test.items()},v21_flags,21017)
    v21_candidate = v21_pred["normal"].robust
    print("V21 robust fit:",v21_info)
v21_result = v21_ranker.route(v21_ref,v21_candidate,v21_q.STUDYTYPE)
v21_sample = pd.read_csv(root/"sample_submission.csv",dtype={v21_id:str})
if list(v21_sample)!=[v21_id,"prediction"] or not v21_sample[v21_id].is_unique or set(v21_sample[v21_id])!=set(v21_result.index):
    raise ValueError("Invalid submission template")
v21_result = v21_result.loc[v21_sample[v21_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path = Path(tmp)/"candidate.csv"
    v21_result.to_csv(path,index_label=v21_id,header=["prediction"])
    saved = pd.read_csv(path,dtype={v21_id:str},converters={"prediction":float}).set_index(v21_id).prediction
    trial = v21_q.index[v21_q.STUDYTYPE.eq(1)]
    if not saved.equals(v21_result.rename("prediction")) or not saved.loc[trial].equals(v21_ref.loc[trial]):
        raise ValueError("Output verification or trial preservation failed")
    path.replace("submission.csv")
print("V21 fixed robust registry correction; V18B trial preserved exactly.")
""")
    return assemble("# V21 • Fixed robust registry correction\n"
                    "85% V18B registry + 15% robust day-99 ranking. "
                    "Trial is unchanged. Attach competition data and pinned SurvivalPFN v0.1 offline version 1.",parts)


def main():
    from peak_reference import SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("artifacts/v21/full"))
    parser.add_argument("--root",type=Path,default=Path("data/raw"))
    parser.add_argument("--oof",type=Path,default=DEFAULT_OOF)
    parser.add_argument("--v20-choice",type=Path,default=DEFAULT_CHOICE)
    parser.add_argument("--allow-unconfirmed",action="store_true")
    a = parser.parse_args()
    manifest = json.loads((a.results/"manifest.json").read_text())
    choice = json.loads((a.results/"choice.json").read_text())
    if (manifest["protocol"]!=PROTOCOL or choice["protocol"]!=PROTOCOL
            or manifest["reference_sha"]!=REFERENCE_SHA
            or manifest["mode"]!="full" or choice["folds"]!=30
            or choice["primary_weight"]!=PRIMARY_WEIGHT
            or manifest["train_files"]!=source_hashes(a.root)
            or manifest["v19_oof_sha256"]!=digest(a.oof)
            or manifest["v20_choice_sha256"]!=digest(a.v20_choice)
            or any(manifest["code"][k]!=digest(Path(__file__).with_name(k))
                   for k in ("panel.py","ranker.py","__main__.py"))):
        raise ValueError("Stale or incomplete V21 evaluation")
    if not choice["promote"] and not a.allow_unconfirmed:
        raise ValueError("V21 did not pass the fixed gate; keep V18B")
    path = a.results/"novartis_v21.ipynb"
    path.write_text(json.dumps(notebook(SOURCE.read_text()),indent=1,ensure_ascii=False))
    print(path,"built only. Run and verify on Kaggle before submitting.")


if __name__=="__main__":
    main()

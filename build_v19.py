"""Combine two offline V18 notebooks after full matched evaluation."""
import json
from pathlib import Path

import pandas as pd

from build_v18 import assemble, book_a, book_b
from peak_reference import SOURCE, SOURCE_SHA, parse_reference, probit_source
from v19 import DEST, choose


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source, probit, percent):
    parts = code(book_b(source,SOURCE_SHA))
    parts.append(Path(__file__).with_name("v19_inference.py").read_text()+"""
v19_ref = read_scores("submission.csv")
Path("submission.csv").unlink()
""")
    parts.extend(code(book_a(probit))[:-1])
    parts.append(f"""
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"a.csv"
    submit_a(root,module,path)
    v19_a = read_scores(path)
study = read_table(root/"test.csv").set_index("USUBJID").STUDYTYPE
result = route_v19(v19_ref,v19_a,study,{percent})
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path = Path(tmp)/"blend.csv"
    result.to_csv(path, index_label="USUBJID", header=["prediction"])
    trial = study.index[study.eq(1)]
    saved = read_scores(path)
    if not saved.equals(result) or not saved.loc[trial].equals(v19_ref.loc[trial]):
        raise ValueError("Output verification failed")
    path.replace("submission.csv")
print("Trial scores preserved exactly. Registry V18A percent", {percent})
""")
    return assemble(f"# V19A • V18B with {percent}% V18A registry ranks\n"
                    "Attach competition data and leoprovorov/survivalpfn-v01-offline version 1.",parts)


if __name__=="__main__":
    d = DEST/"full"
    choice = json.loads((d/"choice.json").read_text())
    scores = pd.read_csv(d/"summary.csv",index_col="split")
    w = choose(scores.loc["original"])
    if choice!=dict(percent=w,source=SOURCE_SHA,folds=30) or set(scores.index)!={"original","repeat"}:
        raise ValueError("Rerun make v19b")
    path = DEST/"novartis_v19a.ipynb"
    if not w or scores.loc["repeat",f"blend_{w}"]<=scores.loc["repeat","reference"]:
        path.unlink(missing_ok=True)
        print("Keep V18B. No positive blend confirmed on repeat.")
    else:
        parse_reference()
        book = notebook(SOURCE.read_text(),probit_source(),w)
        path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
        print(path,"requires offline Kaggle execution")

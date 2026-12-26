"""Build an offline V25 notebook only after its fixed full exact gate passes."""
import argparse
import json
from pathlib import Path

from v23 import __main__ as prior
from v24 import __main__ as v24
from v24.instrument import checked_source,REFERENCE_SHA
from .__main__ import V24_RESULTS,provenance,validate_result


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source,engine_source):
    from build_v18 import book_b,assemble
    checked_source(source)
    parts=code(book_b(source,REFERENCE_SHA))
    # Isolated module namespaces, and the entire incumbent scoring script is
    # unmodified. New model only uses the labeled registry context.
    here=Path(__file__).resolve().parent
    for name,body in (("engine",engine_source),("stable",(here.parent/"v23"/"panel.py").read_text()),
                      ("panel",(here/"panel.py").read_text()),("model",(here/"model.py").read_text())):
        parts.append("from types import ModuleType as V25ModuleType\n"
                     f"v25_{name}=V25ModuleType('v25_{name}')\n"
                     f"exec(compile({body!r},'v25_{name}.py','exec'),v25_{name}.__dict__)\n")
    parts.append("""
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
import tempfile
v25_id=v25_panel.ID
v25_ref=pd.read_csv("submission.csv",dtype={v25_id:str},converters={"prediction":float}).set_index(v25_id).prediction
Path("submission.csv").unlink()
v25_p,v25_flags,v25_x=v25_panel.load(v25_engine,v25_stable,root,"train")
v25_q,_,v25_z=v25_panel.load(v25_engine,v25_stable,root,"test")
if len(v25_p.index.intersection(v25_q.index)):
    raise ValueError("Train/test overlap")
v25_trial=v25_q.index[v25_q.STUDYTYPE.eq(1)]
v25_head=pd.Series(index=v25_trial,dtype=float)
if len(v25_trial):
    with threadpool_limits(limits=1):
        v25_pred,v25_info=v25_model.fit(v25_x,v25_p,v25_flags,v25_z.loc[v25_trial])
    v25_head=v25_pred.robust
    print("V25 robust Cox diagnostics:",v25_info)
v25_result=v25_model.route(v25_ref,v25_q.STUDYTYPE,v25_head)
v25_sample=pd.read_csv(root/"sample_submission.csv",dtype={v25_id:str})
if list(v25_sample)!=[v25_id,"prediction"] or not v25_sample[v25_id].is_unique or set(v25_sample[v25_id])!=set(v25_result.index):
    raise ValueError("Invalid submission template")
v25_result=v25_result.loc[v25_sample[v25_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path=Path(tmp)/"candidate.csv"
    v25_result.to_csv(path,index_label=v25_id,header=["prediction"])
    saved=pd.read_csv(path,dtype={v25_id:str},converters={"prediction":float}).set_index(v25_id).prediction
    reg=v25_q.index[v25_q.STUDYTYPE.eq(2)]
    if (not saved.equals(v25_result.rename("prediction")) or not saved.loc[reg].equals(v25_ref.loc[reg])
            or not saved.between(0,1).all()):
        raise ValueError("Registry parity or output roundtrip failed")
    path.replace("submission.csv")
print("V25 domain-robust trial correction; registry matches same-run V18B exactly.")
""")
    return assemble("# V25 • Shared domain-stratified nonlinear Cox\n"
        "Fixed 75% V18B trial rank + 25% robust survival head. Registry unmodified. "
        "Registry proxy evidence is not true trial validation; attach pinned SurvivalPFN v0.1 offline version 1.",parts)


def main():
    import features as engine
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=prior.DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=prior.DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=prior.DEFAULT_CHOICE)
    a.add_argument("--v23-results",type=Path,default=v24.PRIOR_RESULTS)
    a.add_argument("--v24-results",type=Path,default=V24_RESULTS)
    a.add_argument("--screen-result",type=Path,default=Path("artifacts/v25/screen"))
    a.add_argument("--results",type=Path,default=Path("artifacts/v25/full"))
    args=a.parse_args()
    core=provenance(engine,args.root,args.source,args.oof,args.choice,args.v23_results,args.v24_results)
    validate_result(args.screen_result,core,"screen")
    validate_result(args.results,core,"full")
    book=notebook(args.source.read_text(),Path(engine.__file__).read_text())
    path=args.results/"novartis_v25.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path,"built only. Execute and validate on Kaggle before submission.")


if __name__=="__main__":
    main()

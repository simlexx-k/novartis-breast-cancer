"""Build a V27 Kaggle notebook only after full exact proxy verification."""
import argparse
import json
from pathlib import Path

from v24.instrument import capture_source,digest,CAPTURE
from v24.runtime import read_capture
from v24.replay import capture_path
from v26 import __main__ as v26
from .__main__ import arguments,audit_inputs,validate_result,verify_exact_hashes,risk_scores,COLUMNS
from .runtime import HEAD


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source):
    from build_v18 import assemble,book_b
    patched=capture_source(source)
    parts=code(book_b(patched,digest(patched)))
    # Start clean. The reference runs unchanged except for its read-only
    # capture hook. It is not rerun to produce the Probit component.
    parts.insert(0,f"""from pathlib import Path
if Path({CAPTURE!r}).exists() or Path("submission.csv").exists():
    raise FileExistsError("Start from a clean working directory")
""")
    here=Path(__file__).resolve().parent
    for name,body in (("capture",(here.parent/"v24"/"runtime.py").read_text()),
                      ("runtime",(here/"runtime.py").read_text())):
        parts.append("from types import ModuleType as V27ModuleType\n"
            f"v27_{name}=V27ModuleType('v27_{name}')\n"
            f"exec(compile({body!r},'v27_{name}.py','exec'),v27_{name}.__dict__)\n")
    parts.append(f"""
import pandas as pd
from pathlib import Path
import tempfile
v27_id=v27_runtime.ID
v27_ref=pd.read_csv("submission.csv",dtype={{v27_id:str}},converters={{"prediction":float}}).set_index(v27_id).prediction
Path("submission.csv").unlink()
v27_test=pd.read_csv(root/"test.csv",dtype={{v27_id:str}},usecols=[v27_id,"STUDYTYPE"]).set_index(v27_id)
v27_train=pd.read_csv(root/"train.csv",dtype={{v27_id:str}},usecols=[v27_id])
if (not v27_test.index.is_unique or v27_test.index.hasnans or not v27_train[v27_id].is_unique
        or v27_train[v27_id].isna().any() or set(v27_train[v27_id]).intersection(v27_test.index)
        or not v27_test.STUDYTYPE.isin([1,2]).all()):
    raise ValueError("Invalid study cohorts")
v27_trial=v27_test.index[v27_test.STUDYTYPE.eq(1)]
v27_terms=v27_capture.read_capture(Path({CAPTURE!r}),v27_trial)
v27_capture.verify(v27_terms,v27_ref.loc[v27_trial])
Path({CAPTURE!r}).unlink()
v27_result=v27_runtime.route(v27_ref,v27_test.STUDYTYPE,v27_terms)
v27_sample=pd.read_csv(root/"sample_submission.csv",dtype={{v27_id:str}})
if list(v27_sample)!=[v27_id,"prediction"] or not v27_sample[v27_id].is_unique or set(v27_sample[v27_id])!=set(v27_result.index):
    raise ValueError("Invalid submission template")
v27_result=v27_result.loc[v27_sample[v27_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path=Path(tmp)/"candidate.csv"
    v27_result.to_csv(path,index_label=v27_id,header=["prediction"])
    saved=pd.read_csv(path,dtype={{v27_id:str}},converters={{"prediction":float}}).set_index(v27_id).prediction
    reg=v27_test.index[v27_test.STUDYTYPE.eq(2)]
    if (not saved.equals(v27_result.rename("prediction")) or not saved.loc[reg].equals(v27_ref.loc[reg])
            or not saved.between(0,1).all()):
        raise ValueError("V18B registry parity or CSV roundtrip failed")
    path.replace("submission.csv")
print("V27 trial-only 20% exact Probit correction; same-run V18B registry preserved exactly.")
""")
    return assemble("# V27 • Fixed trial Probit overlay\n"
        "80% V18B trial rank + 20% already fitted trial Probit rank. "
        "The registry predictions are unchanged; no extra model fit is required. "
        "Attach pinned SurvivalPFN v0.1 offline version 1. Evidence is from a reused registry proxy, not labeled trial validation.",parts)


def main():
    import features as engine
    a=argparse.ArgumentParser(description=__doc__)
    arguments(a)
    a.add_argument("--results",type=Path,default=Path("artifacts/v27/full"))
    args=a.parse_args()
    p,records,core,_=audit_inputs(engine,args.root,args.source,args.oof,args.choice,args.v23_results,args.v23_cache,
        args.v24_results,args.v24_cache,args.v25_results,args.v26_results)
    validate_result(args.screen_result,core,"screen")
    quick=validate_result(args.quick_result,core,"quick")
    full=validate_result(args.results,core,"full")
    verify_exact_hashes(quick,records,p,args.v24_cache,"quick")
    verify_exact_hashes(full,records,p,args.v24_cache,"full")
    blocks=[b for b,_ in records]
    # Reproduce every exact V27 OOF prediction from its actual captured
    # original terms before packaging the deployment recipe.
    grid=v26.read_grid(args.results/"oof.csv",COLUMNS,blocks)
    for b in blocks:
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        f=read_capture(capture_path(args.v24_cache,core["v24_signature"],a,v,"exact"),v)
        v26.exact(risk_scores(f.reference,f[HEAD]),grid[b.key],str(b.key))
    book=notebook(args.source.read_text())
    path=args.results/"novartis_v27.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path,"built only. Execute on Kaggle and verify before submission.")


if __name__=="__main__":
    main()

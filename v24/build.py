"""Build V24 only after the complete exact trial-proxy gate passes."""
import argparse
import json
from pathlib import Path

from v20.search import digest
from v23 import __main__ as prior
from v23 import panel as p23
from v23 import runtime as r23

from .__main__ import PROTOCOL,MIN_DRAWS,PRIOR_RESULTS,load_prior,code_hashes,versions
from .instrument import REFERENCE_SHA,checked_source,capture_source,digest as source_digest,CAPTURE


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source,engine_source,public_wide):
    from build_v18 import assemble,book_b
    patched=capture_source(source)
    # V18B's scoring is unaltered; the child only writes an extra private
    # capture, which is checked and removed after routing.
    parts=code(book_b(patched,source_digest(patched)))
    parts.insert(0,f"""from pathlib import Path
if Path({CAPTURE!r}).exists() or Path("submission.csv").exists():
    raise FileExistsError("Start from a clean working directory")
""")
    prior_dir=Path(p23.__file__).resolve().parent
    for name,body in (("engine",engine_source),
                      ("panel",(prior_dir/"panel.py").read_text()),
                      ("pfn",(prior_dir/"runtime.py").read_text()),
                      ("runtime",Path(__file__).with_name("runtime.py").read_text())):
        parts.append("from types import ModuleType as V24ModuleType\n"
                     f"v24_{name}=V24ModuleType('v24_{name}')\n"
                     f"exec(compile({body!r},'v24_{name}.py','exec'),v24_{name}.__dict__)\n")
    parts.append(f"""
import pandas as pd
from pathlib import Path
import tempfile
v24_id=v24_panel.ID
v24_ref=pd.read_csv("submission.csv",dtype={{v24_id:str}},converters={{"prediction":float}}).set_index(v24_id).prediction
Path("submission.csv").unlink()
v24_wide=v24_panel.wide_module({public_wide!r})
v24_p,_,v24_views=v24_panel.load(v24_engine,v24_wide,root,"train")
v24_q,_,v24_query=v24_panel.load(v24_engine,v24_wide,root,"test")
if len(v24_p.index.intersection(v24_q.index)):
    raise ValueError("Train/test overlap")
v24_trial=v24_q.index[v24_q.STUDYTYPE.eq(1)]
v24_terms=v24_runtime.read_capture(Path({CAPTURE!r}),v24_trial)
v24_runtime.verify(v24_terms,v24_ref.loc[v24_trial])
Path({CAPTURE!r}).unlink()
v24_head=pd.Series(index=v24_trial,dtype=float)
if len(v24_trial):
    v24_factory=v24_pfn.make_factory(checkpoint.parent)
    v24_scores,v24_info=v24_pfn.fit(v24_factory,v24_views,v24_p,v24_pfn.take(v24_query,v24_trial))
    v24_head=v24_scores.ensemble
    print("V24 trial PFN context diagnostics:",v24_info)
v24_result=v24_runtime.route(v24_ref,v24_q.STUDYTYPE,v24_terms,v24_head)
v24_sample=pd.read_csv(root/"sample_submission.csv",dtype={{v24_id:str}})
if list(v24_sample)!=[v24_id,"prediction"] or not v24_sample[v24_id].is_unique or set(v24_sample[v24_id])!=set(v24_result.index):
    raise ValueError("Invalid submission template")
v24_result=v24_result.loc[v24_sample[v24_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path=Path(tmp)/"candidate.csv"
    v24_result.to_csv(path,index_label=v24_id,header=["prediction"])
    saved=pd.read_csv(path,dtype={{v24_id:str}},converters={{"prediction":float}}).set_index(v24_id).prediction
    reg=v24_q.index[v24_q.STUDYTYPE.eq(2)]
    if (not saved.equals(v24_result.rename("prediction")) or not saved.loc[reg].equals(v24_ref.loc[reg])
            or not saved.between(0,1).all()):
        raise ValueError("V18B registry parity or roundtrip failed")
    path.replace("submission.csv")
print("V24 direct Day-100 PFN replacement; V18B registry preserved exactly.")
""")
    return assemble("# V24 • Direct Day-100 SurvivalPFN replacement\n"
        "Replace only the PFN term within the original trial Day-100 recipe. "
        "All other trial terms and the registry scores are preserved. "
        "Attach SurvivalPFN v0.1 offline version 1. Registry proxy evidence is not trial validation.",parts)


def verify(results,root,source,oof,choice,v23results,engine):
    m=json.loads((results/"manifest.json").read_text())
    c=json.loads((results/"choice.json").read_text())
    body=p23.wide_source(checked_source(source.read_text()))
    pm=load_prior(root,oof,choice,v23results,engine)
    expected=dict(protocol=PROTOCOL,reference_sha=REFERENCE_SHA,checkpoint_sha=r23.PFN_CHECKPOINT,
        pfn_source_sha=r23.PFN_SOURCE,train_files=pm["train_files"],v23_signature=pm["signature"],
        v23_manifest_sha256=digest(v23results/"manifest.json"),v19_oof_sha256=digest(oof),
        v20_choice_sha256=digest(choice),code=code_hashes(),versions=versions())
    if (any(m[k]!=v for k,v in expected.items()) or m["signature"]!=prior.key_of(expected)
            or m["mode"]!="full" or m["draws"]<MIN_DRAWS or c["mode"]!="full"
            or c["protocol"]!=PROTOCOL or c["folds"]!=30 or m["choice_sha256"]!=digest(results/"choice.json")):
        raise ValueError("Stale or incomplete exact V24 validation")
    if (not c["promote"] or set(c["checks"])!={"exact_full_grid","positive_both","conditional_intervals","pfn_domain_component"}
            or not all(c["checks"].values())):
        raise ValueError("V24 did not pass its fixed exact proxy gate; retain V18B")
    return body


def main():
    import features as engine
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--results",type=Path,default=Path("artifacts/v24/full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=prior.DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=prior.DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=prior.DEFAULT_CHOICE)
    a.add_argument("--v23-results",type=Path,default=PRIOR_RESULTS)
    args=a.parse_args()
    wide=verify(args.results,args.root,args.source,args.oof,args.choice,args.v23_results,engine)
    book=notebook(args.source.read_text(),Path(engine.__file__).read_text(),wide)
    path=args.results/"novartis_v24.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path,"built only. Execute on Kaggle before submitting.")


if __name__=="__main__":
    main()

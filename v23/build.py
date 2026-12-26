"""Build an offline trial-only V23 submission after the complete gate passes."""
import argparse
import json
from pathlib import Path

from v20.search import digest
from v20.inference import checked_weights
from v21.__main__ import fixed_v20
from .panel import REFERENCE_SHA,WIDE_SHA,wide_source
from .runtime import (PFN_CHECKPOINT,PFN_SOURCE,PRIMARY_WEIGHT,CONTEXT_FRACTION,CONTEXT_SEEDS)
from .__main__ import (PROTOCOL,DEFAULT_SOURCE,DEFAULT_OOF,DEFAULT_CHOICE,MIN_DRAWS,
                       train_hashes,code_hashes,versions)


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source,engine_source,public_wide):
    from build_v18 import assemble,book_b
    parts=code(book_b(source,REFERENCE_SHA))
    # V18B executes in a separate process, unchanged. Isolate every new
    # module in the notebook to prevent legacy symbol collisions.
    for name,body in (("engine",engine_source),
                      ("panel",Path(__file__).with_name("panel.py").read_text()),
                      ("runtime",Path(__file__).with_name("runtime.py").read_text())):
        parts.append("from types import ModuleType as V23ModuleType\n"
                     f"v23_{name}=V23ModuleType('v23_{name}')\n"
                     f"exec(compile({body!r},'v23_{name}.py','exec'),v23_{name}.__dict__)\n")
    parts.append(f"""
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
v23_id=v23_panel.ID
v23_ref=pd.read_csv("submission.csv",dtype={{v23_id:str}},converters={{"prediction":float}}).set_index(v23_id).prediction
Path("submission.csv").unlink()
v23_wide=v23_panel.wide_module({public_wide!r})
v23_p,_,v23_views=v23_panel.load(v23_engine,v23_wide,root,"train")
v23_q,_,v23_query=v23_panel.load(v23_engine,v23_wide,root,"test")
if len(v23_p.index.intersection(v23_q.index)):
    raise ValueError("Train/test overlap")
v23_trial=v23_q.index[v23_q.STUDYTYPE.eq(1)]
v23_head=pd.Series(index=v23_trial,dtype=float)
if len(v23_trial):
    v23_factory=v23_runtime.make_factory(checkpoint.parent)
    v23_scores,v23_info=v23_runtime.fit(v23_factory,v23_views,v23_p,v23_runtime.take(v23_query,v23_trial))
    v23_head=v23_scores.ensemble
    print("V23 trial PFN context diagnostics:",v23_info)
v23_result=v23_runtime.route(v23_ref,v23_q.STUDYTYPE,v23_head)
v23_sample=pd.read_csv(root/"sample_submission.csv",dtype={{v23_id:str}})
if list(v23_sample)!=[v23_id,"prediction"] or not v23_sample[v23_id].is_unique or set(v23_sample[v23_id])!=set(v23_result.index):
    raise ValueError("Invalid submission template")
v23_result=v23_result.loc[v23_sample[v23_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path=Path(tmp)/"candidate.csv"
    v23_result.to_csv(path,index_label=v23_id,header=["prediction"])
    saved=pd.read_csv(path,dtype={{v23_id:str}},converters={{"prediction":float}}).set_index(v23_id).prediction
    reg=v23_q.index[v23_q.STUDYTYPE.eq(2)]
    if (not saved.equals(v23_result.rename("prediction")) or not saved.loc[reg].equals(v23_ref.loc[reg])
            or not saved.between(0,1).all()):
        raise ValueError("V18B registry parity or roundtrip failed")
    path.replace("submission.csv")
print("V23 trial-only PFN context correction; V18B registry preserved exactly.")
""")
    return assemble("# V23 • Trial-specific SurvivalPFN context ensemble\n"
        "90% V18B trial rank + 10% fixed context ensemble; V18B registry unchanged. "
        "Attach the pinned SurvivalPFN v0.1 offline version 1. Registry proxy evidence is not trial validation.",parts)


def verify(results,root,source,oof,choice,engine):
    m=json.loads((results/"manifest.json").read_text())
    c=json.loads((results/"choice.json").read_text())
    w=checked_weights(fixed_v20(choice,oof,root/"train.csv"))
    body=wide_source(source.read_text())
    if (m["protocol"]!=PROTOCOL or c["protocol"]!=PROTOCOL or m["mode"]!="full"
            or c["folds"]!=30 or m["draws"]<MIN_DRAWS
            or m["reference_sha"]!=REFERENCE_SHA or m["wide_sha"]!=WIDE_SHA
            or m["checkpoint_sha"]!=PFN_CHECKPOINT or m["pfn_source_sha"]!=PFN_SOURCE
            or m["primary_weight"]!=PRIMARY_WEIGHT or c["primary_weight"]!=PRIMARY_WEIGHT
            or m["context_fraction"]!=CONTEXT_FRACTION or m["context_seeds"]!=list(CONTEXT_SEEDS)
            or m["choice_sha256"]!=digest(results/"choice.json") or m["weights"]!=w
            or m["v19_oof_sha256"]!=digest(oof) or m["v20_choice_sha256"]!=digest(choice)
            or m["train_files"]!=train_hashes(engine,root) or m["code"]!=code_hashes(engine)
            or m["versions"]!=versions()) :
        raise ValueError("Stale or incomplete V23 validation")
    if not c["promote"] or not all(c["checks"].values()):
        raise ValueError("V23 did not pass its fixed proxy gate; retain V18B")
    return body


def main():
    import features as engine
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--results",type=Path,default=Path("artifacts/v23/full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=DEFAULT_CHOICE)
    args=a.parse_args()
    wide=verify(args.results,args.root,args.source,args.oof,args.choice,engine)
    book=notebook(args.source.read_text(),Path(engine.__file__).read_text(),wide)
    path=args.results/"novartis_v23.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path,"built only. Execute on Kaggle before submitting.")


if __name__=="__main__":
    main()

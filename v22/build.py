"""Gate-protected offline Kaggle notebook. The V20 trial branch stays intact."""
import argparse
import json
from pathlib import Path

from v20.build import notebook as v20_notebook,code
from v20.search import REFERENCE_SHA,digest,reference_weights
from v20.inference import checked_weights
from v21.__main__ import fixed_v20
from .__main__ import (PROTOCOL,DEFAULT_OOF,DEFAULT_CHOICE,code_hashes,train_hashes,FULL_SEED,MIN_DRAWS)
from .model import PRIMARY_WEIGHT


def notebook(source,probit,weights,original_weights,engine_source):
    # V20 base already verifies V13 reconstruction and exact V18B trial parity.
    from build_v18 import assemble
    parts=code(v20_notebook(source,probit,weights,original_weights))
    for name,body in [("engine",engine_source),
                      ("panel",Path(__file__).with_name("panel.py").read_text()),
                      ("model",Path(__file__).with_name("model.py").read_text())]:
        parts.append("from types import ModuleType as V22ModuleType\n"
            f"v22_{name}=V22ModuleType('v22_{name}')\n"
            f"exec(compile({body!r},'v22_{name}.py','exec'),v22_{name}.__dict__)\n")
    parts.append(f"""
import pandas as pd
import tempfile
from pathlib import Path
from threadpoolctl import threadpool_limits
v22_id=v22_panel.ID
v22_ref=pd.read_csv("submission.csv",dtype={{v22_id:str}},converters={{"prediction":float}}).set_index(v22_id).prediction
Path("submission.csv").unlink()
v22_p,v22_flags,v22_views=v22_panel.load(v22_engine,root,"train")
v22_q,_,v22_query=v22_panel.load(v22_engine,root,"test")
if len(v22_p.index.intersection(v22_q.index)):
    raise ValueError("Train/test overlap")
v22_reg=v22_q.index[v22_q.STUDYTYPE.eq(2)]
v22_head=pd.Series(index=v22_reg,dtype=float)
if len(v22_reg):
    with threadpool_limits(limits=1):
        v22_pred,v22_info=v22_model.select_fit(v22_views,v22_p,v22_flags,
            v22_model.take(v22_query,v22_reg),{FULL_SEED})
    v22_head=v22_pred.chosen
    print("V22 full-training inner model selection:",v22_info)
v22_result=v22_model.route(v22_ref,v22_q.STUDYTYPE,v22_head)
v22_sample=pd.read_csv(root/"sample_submission.csv",dtype={{v22_id:str}})
if list(v22_sample)!=[v22_id,"prediction"] or not v22_sample[v22_id].is_unique or set(v22_sample[v22_id])!=set(v22_result.index):
    raise ValueError("Invalid sample submission")
v22_result=v22_result.loc[v22_sample[v22_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path=Path(tmp)/"candidate.csv"
    v22_result.to_csv(path,index_label=v22_id,header=["prediction"])
    saved=pd.read_csv(path,dtype={{v22_id:str}},converters={{"prediction":float}}).set_index(v22_id).prediction
    trial=v22_q.index[v22_q.STUDYTYPE.eq(1)]
    if (not saved.equals(v22_result.rename("prediction")) or not saved.loc[trial].equals(v22_ref.loc[trial])
            or not saved.loc[trial].equals(v20_reference.loc[trial])):
        raise ValueError("V22 roundtrip or V18B trial parity failed")
    if not saved.between(0,1).all():
        raise ValueError("Invalid prediction range")
    path.replace("submission.csv")
print("V22 completed; V18B trial preserved exactly; no test density fitting.")
""")
    return assemble("# V22 • Nested nonlinear survival ensemble\n"
        "75% V20 registry rank + 25% nested-selected nonlinear head. V18B trial unchanged. "
        "Use the pinned SurvivalPFN v0.1 offline version 1 attachment.",parts)


def verify(results,root,oof,choice,engine):
    m=json.loads((results/"manifest.json").read_text())
    c=json.loads((results/"choice.json").read_text())
    w=checked_weights(fixed_v20(choice,oof,root/"train.csv"))
    if (m["protocol"]!=PROTOCOL or c["protocol"]!=PROTOCOL or m["mode"]!="full"
            or m["reference_sha"]!=REFERENCE_SHA or m["folds"]!=30 or c["folds"]!=30
            or m["draws"]<MIN_DRAWS or m["primary_weight"]!=PRIMARY_WEIGHT or c["primary_weight"]!=PRIMARY_WEIGHT
            or m["choice_sha256"]!=digest(results/"choice.json")
            or m["train_files"]!=train_hashes(engine,root) or m["code"]!=code_hashes(engine)
            or m["weights"]!=w or m["v19_oof_sha256"]!=digest(oof) or m["v20_choice_sha256"]!=digest(choice)):
        raise ValueError("Stale or incomplete V22 validation")
    if not c["promote"] or not all(c["checks"].values()):
        raise ValueError("V22 did not pass its predeclared gate. Retain V18B.")
    return w


def main():
    import features as engine
    from peak_reference import SOURCE,probit_source
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--results",type=Path,default=Path("artifacts/v22/full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--oof",type=Path,default=DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=DEFAULT_CHOICE)
    args=a.parse_args()
    w=verify(args.results,args.root,args.oof,args.choice,engine)
    book=notebook(SOURCE.read_text(),probit_source() if w.get("registry") else "",w,
                  reference_weights(SOURCE),Path(engine.__file__).read_text())
    path=args.results/"novartis_v22.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path,"built only. Execute and verify on Kaggle before submitting.")


if __name__=="__main__":
    main()

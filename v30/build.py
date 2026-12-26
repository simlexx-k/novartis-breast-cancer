"""Build a self-contained competition notebook only after nested and domain gates."""
import argparse
import json
from pathlib import Path

from v24.instrument import fold_source
from v27.build import notebook as v27_notebook,code
from v28.build import MARKER,OLD_PRINT
from .__main__ import arguments,check_paths,load,verify_stage


def notebook(source,engine_source):
    from build_v18 import assemble
    here=Path(__file__).resolve().parent
    parts=code(v27_notebook(source))
    if sum(c.count(MARKER) for c in parts)!=1 or sum(c.count(OLD_PRINT) for c in parts)!=1:
        raise ValueError("Unexpected V27 scoring boundary")
    inner_source=fold_source(source)
    modules=(("engine",engine_source),("stable",(here.parent/"v23"/"panel.py").read_text()),
             ("panel",(here.parent/"v25"/"panel.py").read_text()),
             ("runtime",(here/"runtime.py").read_text()),("worker",(here/"worker.py").read_text()))
    hook=MARKER+"\n"
    for name,body in modules:
        hook+=(f"v30_{name}=V27ModuleType('v30_{name}')\n"
               f"exec(compile({body!r},'v30_{name}.py','exec'),v30_{name}.__dict__)\n")
    hook+=f"""
if len(v27_trial):
    from threadpoolctl import threadpool_limits
    v30_p,_,v30_x=v30_panel.load(v30_engine,v30_stable,root,"train")
    v30_q,_,v30_z=v30_panel.load(v30_engine,v30_stable,root,"test")
    if (not v30_q.index.equals(v27_test.index) or not v30_q.STUDYTYPE.equals(v27_test.STUDYTYPE)
            or len(v30_p.index.intersection(v30_q.index))):
        raise ValueError("V30 source/query cohort differs")
    # The entire residual is TRAINED inside Kaggle from the supplied labeled
    # train cohort. Do not embed private OOF predictions or fitted coefficients.
    with tempfile.TemporaryDirectory(prefix="v30_production_") as v30_dir:
        v30_frames,_=v30_worker.inner(v30_engine,root,{inner_source!r},Path(checkpoint).parent,
            v30_p,Path(v30_dir),"production_ephemeral",v27_capture,v30_runtime,True,"production")
        with threadpool_limits(limits=1):
            v30_model=v30_runtime.fit(v30_p,v30_x,v30_frames)
        v27_result=v30_runtime.route(v27_result,v27_test.STUDYTYPE,v27_terms,
                                      v30_z.loc[v27_trial],v30_model)
"""
    parts=[c.replace(MARKER,hook).replace(OLD_PRINT,
           "V30 nested residual; same-run V18B registry preserved exactly.") for c in parts]
    return assemble("# V30 • Strictly nested V27 ranking residual\n"
        "Three exact training-only inner cross-fits followed by a regularized bounded residual. "
        "All fitting takes place on competition-provided training data; the registry route is unchanged. "
        "Attach pinned SurvivalPFN v0.1 offline version 1. Registry-proxy evidence only.",parts)


def main():
    import features as engine
    a=argparse.ArgumentParser(description=__doc__);arguments(a);args=a.parse_args();check_paths(args)
    state=load(args)
    verify_stage(state,args.results_root/"quick","quick")
    verify_stage(state,args.results_root/"full","full")
    verify_stage(state,args.results_root/"domain","domain")
    path=args.results_root/"full"/"novartis_v30.ipynb"
    path.write_text(json.dumps(notebook(args.source.read_text(),Path(engine.__file__).read_text()),indent=1,ensure_ascii=False))
    print(path,"built only; run on Kaggle and verify before submitting.")


if __name__=="__main__": main()

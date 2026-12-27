"""Build the audited V38 exploratory submission without changing audit hashes."""
import argparse
import ast
import json
import os
import re
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v20.report import bootstrap
from v23 import __main__ as prior
from v26 import metrics
from v27.build import notebook as v27_notebook,code
from v28.build import MARKER,OLD_PRINT
from v29 import __main__ as v29
from v37 import __main__ as v37
from v38 import __main__ as audit

REPO=Path(__file__).resolve().parent
KERNEL_SLUG="novartis-v38-exploratory"
TITLE="Novartis V38 Exploratory"
BOOK_NAME="novartis_v38_exploratory.ipynb"
UPLOAD=Path("artifacts/kaggle/v38-exploratory")


def metadata(owner,gpu=False):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",owner):
        raise ValueError("Invalid Kaggle username")
    return dict(id=f"{owner}/{KERNEL_SLUG}",title=TITLE,code_file=BOOK_NAME,
        language="python",kernel_type="notebook",is_private="true",
        enable_gpu="true" if gpu else "false",enable_internet="false",
        dataset_sources=["leoprovorov/survivalpfn-v01-offline"],
        competition_sources=["novartis-breastcancer"],kernel_sources=[],model_sources=[])


def extract(path,names,assignments=()):
    """Keep only exact reviewed functions/constants, preserving source text."""
    s=(REPO/path).read_text()
    found={}
    for n in ast.parse(s).body:
        name=(n.name if isinstance(n,ast.FunctionDef) else
              n.targets[0].id if isinstance(n,ast.Assign) and len(n.targets)==1
              and isinstance(n.targets[0],ast.Name) else None)
        if name in names or name in assignments:
            if name in found or (name in names and not isinstance(n,ast.FunctionDef)):
                raise ValueError("Unexpected reviewed source shape: "+path)
            found[name]=ast.get_source_segment(s,n)
    if set(found)!=set(names)|set(assignments):
        raise ValueError("Incomplete reviewed source: "+path)
    return "\n\n".join(found[k] for k in (*assignments,*names))+"\n"


def sources():
    # These functions/constants come from code SHA256-checked by the complete
    # V38/V37 provenance chain. Keep them verbatim rather than reimplementing.
    panel="import numpy as np\nimport pandas as pd\n"
    panel+=extract("v23/panel.py",("scheduled",),("ID",))
    panel+=extract("v35/panel.py",("tables_views","build_views"),
                   ("DAY","TRAIN_VIEWS","HELD_VIEW","VIEWS","EARLY_DAY"))
    ops="import numpy as np\nimport pandas as pd\nfrom scipy.linalg import cholesky,solve_triangular\nfrom scipy.optimize import minimize\nfrom scipy.special import expit\n"
    ops+=extract("v31/model.py",("rank",))
    ops+=extract("v33/model.py",("combine",),("RIDGE","KERNEL_WEIGHTS"))
    ops+=extract("v34/teacher.py",("validate_labels",))
    ops+=extract("v36/model.py",("prepare",))
    ops+=extract("probit_tuning.py",("polynomial_kernel","fit_kernel_arrays"))
    return panel,ops


def load_ops():
    p,s=sources()
    panel=ModuleType("v38_panel")
    exec(compile(p,"v38_panel.py","exec"),panel.__dict__)
    ops=ModuleType("v38_ops")
    ops.panel=panel
    exec(compile(s,"v38_ops.py","exec"),ops.__dict__)
    return ops


def notebook(source,probit_source,engine_source):
    from build_v18 import assemble
    parts=code(v27_notebook(source))
    if sum(c.count(MARKER) for c in parts)!=1 or sum(c.count(OLD_PRINT) for c in parts)!=1:
        raise ValueError("Unexpected V27 scoring boundary")
    panel,ops=sources()
    modules=(("engine",engine_source),("clinical",probit_source),
             ("panel",panel),("ops",ops),("production",(REPO/"v38_production.py").read_text()),
             ("runtime",(REPO/"v38/runtime.py").read_text()))
    hook=MARKER+"\n"
    for name,body in modules:
        hook+=f"v38_{name}=V27ModuleType('v38_{name}')\n"
        if name=="ops":
            hook+="v38_ops.panel=v38_panel\n"
        hook+=f"exec(compile({body!r},'v38_{name}.py','exec'),v38_{name}.__dict__)\n"
    hook+="""
if len(v27_trial):
    v38_clinical.torch.set_num_threads(1)
    v38_head=v38_production.load_head(v38_clinical,v38_engine,v38_ops,root,v27_test.STUDYTYPE)
    v27_result=v38_runtime.route(v27_result,v27_test.STUDYTYPE,v38_head)
"""
    parts=[c.replace(MARKER,hook).replace(OLD_PRINT,
        "V38 exploratory: 90% V27 trial rank + 10% exact polynomial control; V27 registry unchanged.")
        for c in parts]
    return assemble("# V38 • Exploratory polynomial reinforcement\n"
        "Audited frozen 90:10 trial-only overlay, selected post-hoc from V37 on reused registry outcomes. "
        "29/30 positive folds vs V27; no independent labeled trial validation or model promotion. "
        "The full reference runs once; two extra single-full-fit polynomial rankers use only the competition training data. "
        "No cached OOF or fitted parameters are embedded. Attach pinned SurvivalPFN v0.1 offline version 1.",parts)


def same_decision(saved,fresh):
    if isinstance(fresh,dict):
        return isinstance(saved,dict) and set(saved)==set(fresh) and all(same_decision(saved[k],v) for k,v in fresh.items())
    if isinstance(fresh,bool) or isinstance(fresh,str) or fresh is None:
        return type(saved)==type(fresh) and saved==fresh
    if isinstance(fresh,(float,int)):
        return type(saved) in (float,int) and bool(np.isclose(saved,fresh,rtol=0,atol=1e-12))
    return saved==fresh


def verify_audit(dest,core,p,exact,g37,g29):
    m=audit.read_json(dest/"manifest.json")
    actual={k:v for k,v in m.items() if k not in {"signature","result_hashes"}}
    if (prior.key_of(actual)!=prior.key_of(core) or m["signature"]!=prior.key_of(core)
            or set(m["result_hashes"])!=set(audit.FILES)
            or any(search.digest(dest/k)!=h for k,h in m["result_hashes"].items())):
        raise ValueError("Changed/incomplete V38 audit")
    draws=core["draws"]
    if type(draws) is not int or draws<audit.MIN_DRAWS:
        raise ValueError("Incomplete V38 paired draws")
    folds,grid=audit.check_cached_scores(dest,exact,audit.COLUMNS,
                          lambda b,f,s:audit.audit_scores(b,f,g37,g29))
    # Compute the paired intervals again, not merely trust the saved CSV.
    boot={}
    for b,f in exact:
        x=grid[b.key];pos=p.index.get_indexer(x.index)
        if (pos<0).any():
            raise ValueError("Unknown V38 validation patient")
        c=metrics.credits(b.i,b.j,x)
        boot.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c))
    with threadpool_limits(limits=1):
        paired=bootstrap(p,boot,list(audit.BOOT),draws)
    saved=pd.read_csv(dest/"paired.csv")
    pd.testing.assert_frame_equal(saved,paired,check_dtype=False,check_exact=False,rtol=0,atol=1e-12)
    decision=audit.gate(folds,paired,draws)
    if (not same_decision(audit.read_json(dest/"choice.json"),decision)
            or decision["audit_ready"] is not True or decision["promote"] is not False):
        raise ValueError("V38 audit is not verified and exploratory-ready")
    return decision,m


def verify_inputs(args):
    import features as engine
    audit.check_dest(args)
    p,exact,core29=v29.load_inputs(args)
    ref=audit.read_json(args.v28_results/"manifest.json")
    core28={k:v for k,v in ref.items() if k not in {"draws","result_hashes","signature"}}
    if prior.key_of(core28)!=ref["signature"]:
        raise ValueError("Invalid V28 core")
    m29,g29=audit.verify_v29(args.v29_results,core29,exact)
    train=prior.train_hashes(engine,args.root)
    m37,g37=audit.verify_v37(args.v37_results,core28,train,exact,REPO)
    core=dict(protocol=audit.PROTOCOL,weight=audit.WEIGHT,selected_from="V37 diagnostic kernel_overlay",
        reference=core29,train_files=train,draws=audit.read_json(args.results/"manifest.json")["draws"],
        min_gain=audit.MIN_GAIN,min_wins=audit.MIN_WINS,
        v29_signature=m29["signature"],v37_signature=m37["signature"],
        input_hashes={k:search.digest(q) for k,q in {
            "v28_manifest":args.v28_results/"manifest.json","v29_manifest":args.v29_results/"manifest.json",
            "v37_manifest":args.v37_results/"manifest.json","v37_oof":args.v37_results/"oof.csv"}.items()},
        code={q.name:search.digest(q) for q in sorted((REPO/"v38").glob("*.py")) if not q.name.startswith("test_")})
    return verify_audit(args.results,core,p,exact,g37,g29)


def build(args):
    if not args.acknowledge_exploratory:
        raise ValueError("Explicit --acknowledge-exploratory required")
    dest=UPLOAD.resolve()
    for k,v in vars(args).items():
        if isinstance(v,Path):
            q=v.resolve()
            if q==dest or q in dest.parents or dest in q.parents:
                raise ValueError("Upload overlaps protected input: "+k)
    decision,m=verify_inputs(args)
    print("Verified V38 audit, all exact folds and paired intervals. No local fits.",flush=True)
    import peak_reference
    source=args.source.read_text()
    if peak_reference.fingerprint(source)!=peak_reference.SOURCE_SHA:
        raise ValueError("Unreviewed source")
    peak_reference.SOURCE=args.source
    if args.preflight:
        # Test the real local source/query schema and exact feature parity
        # before burning another Kaggle run. No survival-model fitting.
        import features as engine
        from v38_production import prepare_inputs
        module=peak_reference.load_probit()
        module.torch.set_num_threads(1)
        study=engine.read_table(args.root/"test.csv").set_index(audit.ID).STUDYTYPE
        ops=load_ops()
        prepared=prepare_inputs(module,engine,ops,args.root,study)
        if prepared is None:
            print("V38 preflight: no local trial query; trial-only checks skipped.",flush=True)
        else:
            views,y,query=prepared
            with threadpool_limits(limits=1):
                a,targets,cols=ops.prepare(module,views,y.index,query)
            print(f"V38 preflight PASS: {len(y)} source, {len(query)} trial query, "
                  f"{len(cols)} selected features; no kernel fits.",flush=True)
    book=notebook(source,peak_reference.probit_source(),(REPO/"features.py").read_text())
    meta=metadata(args.owner,args.gpu)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    if set(p.name for p in dest.iterdir())-{BOOK_NAME,"kernel-metadata.json"}:
        raise ValueError("Unexpected files in upload folder")
    for name,obj in ((BOOK_NAME,book),("kernel-metadata.json",meta)):
        tmp=dest/(name+".tmp")
        tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False));tmp.replace(dest/name)
    receipt=args.results.parent/"exploratory";receipt.mkdir(mode=0o700,parents=True,exist_ok=True)
    (receipt/"build_receipt.json").write_text(json.dumps(dict(protocol=audit.PROTOCOL,
        exploratory=True,promote=False,audit_ready=decision["audit_ready"],
        wins=decision["wins"],gain=decision["gain_over_v27"],audit_signature=m["signature"],
        audit_manifest_sha256=search.digest(args.results/"manifest.json"),
        notebook_sha256=search.digest(dest/BOOK_NAME),kernel=meta["id"],
        code={k:search.digest(REPO/k) for k in ("v38_exploratory.py","v38_production.py")}),indent=2))
    print(dest,"ready for kaggle kernels push; not submitted.",flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    v29.arguments(a)
    a.add_argument("--v29-results",type=Path,default=Path("artifacts/v29/full"))
    a.add_argument("--v37-results",type=Path,default=Path("artifacts/v37/screen"))
    a.set_defaults(results=Path("artifacts/v38/full"))
    a.add_argument("--acknowledge-exploratory",action="store_true")
    a.add_argument("--owner",default="simonkosgei")
    a.add_argument("--gpu",action="store_true")
    a.add_argument("--preflight",action="store_true",help="Check local production features before packaging; no survival fits")
    args=a.parse_args()
    if not args.acknowledge_exploratory:
        a.error("Explicit --acknowledge-exploratory required")
    os.umask(0o077)
    build(args)


if __name__=="__main__":main()

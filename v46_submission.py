"""Build the fixed V46 registry overlay after a read-only replay of the full gate."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import re

import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v45 import __main__ as prior
from v46 import __main__ as evaluation, instrument, replay

REPO = evaluation.REPO
BOOK = "novartis_v46.ipynb"
UPLOAD = Path("artifacts/kaggle/v46")
RECEIPT = Path("artifacts/v46/submission/build_receipt.json")
REPORTS = ("summary.csv", "stability.csv", "folds.csv", "paired.csv",
           "domain_holdouts.csv", "domain_pair_folds.csv", "domain_pair_summary.csv")
HITS = ["reference_cache", "registry_cache"]


def read_json(path):
    return json.loads(path.read_text())


class ReadOnlyCache(replay.Cache):
    def __init__(self, path, signature):
        self.path, self.signature = path, signature
        if not path.is_dir():
            raise FileNotFoundError(path)

    def paths(self, kind, meta):
        key = replay.key_of(dict(signature=self.signature, kind=kind, **meta))
        path = self.path/kind/(key+".csv")
        return path, path.with_suffix(".receipt.json"), key

    def load(self, *args, **kwargs):
        result = super().load(*args, **kwargs)
        if result is None:
            raise FileNotFoundError("Missing V46 validation receipt: "+str(self.paths(args[0],args[1])[0]))
        return result

    def save(self, *args, **kwargs):
        raise RuntimeError("Submission builder must never fit or write a validation cache")


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, (int,float)) and not isinstance(b,bool):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def compare_reports(results, manifest, reports):
    if set(manifest["output_sha256"]) != set(REPORTS) or set(reports) != set(REPORTS):
        raise ValueError("Unexpected V46 report inventory")
    for name in REPORTS:
        path = results/name
        if search.digest(path) != manifest["output_sha256"][name]:
            raise ValueError("Changed V46 report: "+name)
        saved = pd.read_csv(path)
        # Cache-hit flags describe execution of the original run, not science.
        computed = reports[name].reset_index(drop=True)
        pd.testing.assert_frame_equal(saved.drop(columns=HITS,errors="ignore"),
            computed.drop(columns=HITS,errors="ignore"), check_dtype=False,
            check_exact=False, rtol=0, atol=1e-12)


def verify(args):
    m = read_json(args.results/"manifest.json")
    core = m["core"]
    if (m["mode"] != "full" or not isinstance(m["draws"],int)
            or m["draws"] < evaluation.MIN_DRAWS or m["signature"] != replay.key_of(core)):
        raise ValueError("Expected intact, full V46 manifest with at least 2000 draws")
    inputs = evaluation.verify_screen(args.root,args.oof,args.choice,args.reference,args.screen)
    p, flags, files = evaluation.validate_data(args.root)
    source = args.reference.read_text()
    weights = search.reference_weights(args.reference)
    scripts = {str(d): instrument.digest(instrument.worker(source,d)) for d in (None,"surveys=0","surveys=1")}
    deps = {f:search.digest(REPO/f) for f in evaluation.DEPS}
    deps.update({str(q.relative_to(REPO)):search.digest(q) for q in sorted((REPO/"v46").glob("*.py"))
                 if not q.name.startswith("test_")})
    current = dict(protocol=evaluation.PROTOCOL,source=search.REFERENCE_SHA,train_files=files,
        prior=inputs,scripts=scripts,dependencies=deps,versions=evaluation.dependency_versions(),
        seeds=evaluation.SEEDS,weight=prior.WEIGHT,v20_weights=prior.V20_WEIGHTS,threads=core["threads"])
    if len(p)!=1146 or replay.key_of(current)!=m["signature"]:
        raise ValueError("V46 code, data, dependencies or frozen protocol changed")
    # Refuse stale/missing reports before any expensive bootstrap.
    if set(m["output_sha256"]) != set(REPORTS) or any(
            search.digest(args.results/name)!=m["output_sha256"][name] for name in REPORTS):
        raise ValueError("V46 report integrity failed")
    runner = replay.Replayer(args.root,source,weights,ReadOnlyCache(args.cache/m["signature"],m["signature"]))
    with threadpool_limits(limits=1):
        reports, decision = evaluation.evaluate(p,flags,runner,"full",m["draws"])
    compare_reports(args.results,m,reports)
    if (not same(decision,read_json(args.results/"choice.json"))
            or decision["submission_ready"] is not True or decision["promote"] is not False
            or (decision["folds"],decision["domain_holdouts"])!=(20,6)
            or decision["fixed_weight"]!=.2 or not all(decision["checks"].values())):
        raise ValueError("Full V46 gate failed or choice changed")
    return m,decision,source,weights


def runtime_source():
    # Embed the exact tested V45 rule, not a second implementation.
    body = (REPO/"v20/inference.py").read_text()
    code = (REPO/"v45/__main__.py").read_text()
    for name in ("WEIGHT","V20_WEIGHTS","candidate","route"):
        nodes = [n for n in ast.parse(code).body if
            (isinstance(n,ast.FunctionDef) and n.name==name) or
            (isinstance(n,ast.Assign) and len(n.targets)==1 and
             isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)]
        if len(nodes)!=1:
            raise ValueError("V45 rule layout changed: "+name)
        body += "\n"+ast.get_source_segment(code,nodes[0])+"\n"
    compile(body,"v46_runtime.py","exec")
    return body


def dual_capture(source):
    from v24 import instrument as trial
    from v20.build import instrument as registry
    # Both helpers authenticate the same original source; combine only their
    # read-only additions at the shared, post-scoring boundary.
    prefix,suffix = source.split(trial.MARKER)
    with_trial = trial.capture_source(source)
    with_registry = registry(source)
    tail = trial.MARKER+suffix
    if not all(s.startswith(prefix) and s.endswith(tail) for s in (with_trial,with_registry)):
        raise ValueError("Capture hooks changed the scoring recipe")
    hook = with_registry[len(prefix):-len(tail)]
    out = trial.replace_one(with_trial,trial.MARKER,hook+trial.MARKER)
    compile(out,"v46_reference.py","exec")
    return out


def cells(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source,probit,weights):
    from build_v18 import assemble,book_a,book_b
    from v24.instrument import CAPTURE,digest
    patched = dual_capture(source)
    a = cells(book_a(probit))
    if a[-1].strip() != 'submit_a(root,module,"submission.csv")':
        raise ValueError("Unexpected V18A final cell")
    parts = [f"""from pathlib import Path
if any(Path(p).exists() for p in ('submission.csv',{CAPTURE!r},'v20_terms.csv')):
    raise FileExistsError("Start V46 in a clean working directory")
"""]
    parts += cells(book_b(patched,digest(patched)))
    # These namespaces survive old inlined definitions in the V18A notebook.
    for name,body in (("capture",(REPO/"v24/runtime.py").read_text()),
                      ("trial",(REPO/"v27/runtime.py").read_text()),
                      ("runtime",runtime_source())):
        parts.append("from types import ModuleType as V46ModuleType\n"
                     f"v46_{name}=V46ModuleType('v46_{name}')\n"
                     f"exec(compile({body!r},'v46_{name}.py','exec'),v46_{name}.__dict__)")
    parts.append(f"""
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
v46_id=v46_runtime.ID
v46_root=root
v46_ref=pd.read_csv("submission.csv",dtype={{v46_id:str}},converters={{"prediction":float}}).set_index(v46_id).prediction
# Do not leave a fallback submission if a later check fails.
Path("submission.csv").unlink()
v46_test=pd.read_csv(v46_root/"test.csv",dtype={{v46_id:str}},usecols=[v46_id,"STUDYTYPE"]).set_index(v46_id)
v46_train=pd.read_csv(v46_root/"train.csv",dtype={{v46_id:str}},usecols=[v46_id])
if (not v46_test.index.is_unique or v46_test.index.hasnans or not v46_train[v46_id].is_unique
        or v46_train[v46_id].isna().any() or set(v46_train[v46_id]).intersection(v46_test.index)
        or not v46_test.STUDYTYPE.isin([1,2]).all()):
    raise ValueError("Invalid study cohorts")
v46_t=v46_test.index[v46_test.STUDYTYPE.eq(1)]
v46_r=v46_test.index[v46_test.STUDYTYPE.eq(2)]
v46_trial_terms=v46_capture.read_capture(Path({CAPTURE!r}),v46_t)
v46_capture.verify(v46_trial_terms,v46_ref.loc[v46_t])
v46_v27=v46_trial.route(v46_ref,v46_test.STUDYTYPE,v46_trial_terms)
v46_weights={weights!r}
v46_terms=pd.read_csv("v20_terms.csv",dtype={{v46_id:str}},converters={{k:float for k in v46_weights}}).set_index(v46_id)
if (not v46_terms.index.is_unique or set(v46_terms.index)!=set(v46_r)
        or list(v46_terms)!=list(v46_weights)):
    raise ValueError("Unexpected registry capture IDs or components")
v46_terms=v46_terms.loc[v46_r]
v46_runtime.check_scores(v46_terms)
if len(v46_r):
    # The pinned V13 rank01 uses 0.5 for a singleton.
    v46_rebuilt=v46_capture.rank(sum(w*v46_capture.rank(v46_terms[k].to_numpy()) for k,w in v46_weights.items()))
    if not np.array_equal(v46_rebuilt,v46_v27.loc[v46_r].to_numpy(float)):
        raise ValueError("V13 registry reconstruction mismatch")
v46_terms=v46_terms.add_prefix("only_")
Path({CAPTURE!r}).unlink()
Path("v20_terms.csv").unlink()
""")
    # Execute only when registry rows exist. Use the proven production V18A
    # notebook recipe (fixed seed 17017), in its own namespace.
    parts.append(f"""
import sys
if len(v46_r):
    v46_a=V46ModuleType('v46_v18a')
    sys.modules[v46_a.__name__]=v46_a
    try:
        for v46_cell in {a[:-1]!r}:
            exec(compile(v46_cell,'v46_v18a.py','exec'),v46_a.__dict__)
        with tempfile.TemporaryDirectory() as tmp:
            v46_path=Path(tmp)/"registry.csv"
            v46_a.submit_a(v46_root,v46_a.module,v46_path)
            v46_a_scores=pd.read_csv(v46_path,dtype={{v46_id:str}},converters={{"prediction":float}}).set_index(v46_id).prediction
        if not v46_a_scores.index.is_unique or set(v46_a_scores.index)!=set(v46_test.index):
            raise ValueError("Invalid V18A output IDs")
        v46_runtime.check_scores(v46_a_scores.to_frame("prediction"))
        v46_terms["registry"]=v46_a_scores.loc[v46_r]
    finally:
        sys.modules.pop(v46_a.__name__,None)
else:
    v46_terms["registry"]=pd.Series(index=v46_r,dtype=float)
""")
    parts.append("""
v46_result=v46_runtime.route(v46_v27,v46_test.STUDYTYPE,v46_terms)
v46_sample=pd.read_csv(v46_root/"sample_submission.csv",dtype={v46_id:str})
if (list(v46_sample)!=[v46_id,"prediction"] or not v46_sample[v46_id].is_unique
        or set(v46_sample[v46_id])!=set(v46_result.index)):
    raise ValueError("Invalid sample submission template")
v46_result=v46_result.loc[v46_sample[v46_id]].rename("prediction")
with tempfile.TemporaryDirectory(dir=".") as tmp:
    v46_path=Path(tmp)/"candidate.csv"
    v46_result.to_csv(v46_path,index_label=v46_id,header=["prediction"])
    v46_saved=pd.read_csv(v46_path,dtype={v46_id:str},converters={"prediction":float}).set_index(v46_id).prediction
    if (not v46_saved.equals(v46_result) or not v46_saved.loc[v46_t].equals(v46_v27.loc[v46_t])
            or not v46_saved.between(0,1).all()):
        raise ValueError("Trial parity or CSV roundtrip failed")
    v46_path.replace("submission.csv")
print("V46 verified: V27 trial unchanged; registry fixed 80% V27 / 20% V20.",flush=True)
""")
    return assemble("# V46 • Fixed registry shrinkage\n"
        "V27 trial scores are unchanged. Registry uses 80% original reference rank + "
        "20% V20 rank (46% V18A, 54% compact IPCW). "
        "Validated on fresh registry partitions, not independently labeled clinical trials. "
        "Attach pinned SurvivalPFN v0.1 offline version 1.",parts)


def metadata(owner):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",owner):
        raise ValueError("Invalid Kaggle user name")
    return dict(id=f"{owner}/novartis-v46",title="Novartis V46",code_file=BOOK,
        language="python",kernel_type="notebook",is_private="true",enable_gpu="false",
        enable_internet="false",dataset_sources=["leoprovorov/survivalpfn-v01-offline"],
        competition_sources=["novartis-breastcancer"],kernel_sources=[],model_sources=[])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name,default in (("root","data/raw"),("oof","artifacts/v19/full/oof.csv"),
                         ("choice","artifacts/v20/full/choice.json"),("screen","artifacts/v45/screen"),
                         ("reference","artifacts/research/peak/novartis-bc-v13-peak-072.py"),
                         ("cache","artifacts/v46/cache"),("results","artifacts/v46/full")):
        parser.add_argument("--"+name,type=Path,default=Path(default))
    parser.add_argument("--owner",default="simonkosgei")
    parser.add_argument("--acknowledge-exploratory",action="store_true")
    args=parser.parse_args()
    if not args.acknowledge_exploratory:
        parser.error("Explicit --acknowledge-exploratory required")
    os.umask(0o077)
    meta=metadata(args.owner)
    for value in vars(args).values():
        if isinstance(value,Path):
            p=value.resolve()
            for out in (UPLOAD.resolve(),RECEIPT.resolve()):
                if p==out or p.is_relative_to(out) or out.is_relative_to(p):
                    raise ValueError("Output overlaps validation input")
    m,d,source,weights=verify(args)
    print("All 26 cached observations, reports and paired bootstrap independently verified. No refits.",flush=True)
    import peak_reference
    peak_reference.SOURCE=args.reference
    book=notebook(source,peak_reference.probit_source(),weights)
    UPLOAD.mkdir(parents=True,exist_ok=True,mode=0o700)
    if {p.name for p in UPLOAD.iterdir()}-{BOOK,"kernel-metadata.json"}:
        raise ValueError("Unexpected files in V46 upload folder")
    replay.atomic_json(UPLOAD/BOOK,book)
    replay.atomic_json(UPLOAD/"kernel-metadata.json",meta)
    RECEIPT.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    replay.atomic_json(RECEIPT,dict(protocol=evaluation.PROTOCOL,exploratory=True,
        signature=m["signature"],manifest_sha256=search.digest(args.results/"manifest.json"),
        choice_sha256=search.digest(args.results/"choice.json"),notebook_sha256=search.digest(UPLOAD/BOOK),
        kernel=meta["id"],fixed_weight=prior.WEIGHT,v20_weights=prior.V20_WEIGHTS,
        gain=d["gain_over_v27"],checks=d["checks"],submission_ready=True,promote=False))
    print(UPLOAD,"ready for kaggle kernels push; no submission performed.",flush=True)


if __name__=="__main__":
    main()

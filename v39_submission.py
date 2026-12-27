"""Build a fixed 50% V39 exploratory Kaggle candidate from the two-domain recovery.

Never refit a validation model, mutate an audit/cache, select weights, or submit.
The production notebook runs the original pinned reference and two polynomial
kernels on competition data only; neither domain-specific adapter is deployed.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import v39_recover as first
import v39_recover2 as second
import v38_exploratory as previous
from v24.instrument import checked_source, digest, fold_source, replace_one
from v24.replay import capture_path
from v24.runtime import read_capture
from v27.build import notebook as v27_notebook,code
from v28.build import MARKER,OLD_PRINT
from v39 import __main__ as base, model

REPO=Path(__file__).resolve().parent
UPLOAD=Path("artifacts/kaggle/v39")
BOOK="novartis_v39.ipynb"
SLUG="novartis-v39"
TITLE="Novartis V39"
RESULTS=base.ROOT/"recovered2-full"
# Previously reviewed production wrappers, not included in the original V39
# cache signature. The actual feature/fit functions are in the V39 base core.
WRAPPERS={
    "v38_exploratory.py":"0bcdaf69b5af9f72fd1e21406d6603c4f432466c5c31cbf978f74d8374590195",
    "v38_production.py":"85dd89de6659af05f6c446d01a5b747900c1b9a0b7f76495070c63ffefd90ac3",
    "v27/build.py":"6b6640b72b9143ce390bf0283c33e293bc42f1cbf99e117342ad02b3a18bbda5",
    "v28/build.py":"2cbb960382e2fbcbcafb82f29478e219d5ebff70256571690449f7eda84bfb7f",
    "build_v18.py":"a9c6fe992469e233159cd2d5507e20f09243cdec6c8b3faf4b0098bd0fac4d16",
    "v18b_runner.py":"49ede64e7d6ad8439847f5628cdfd58358bb490c08525605441ce59861e21ec8",
    "v38/runtime.py":"635363bc40e40229ed280c2159138ab1b1d4c70f61d97a6920bc1a0f3c0a2532",
}


def metadata(owner):
    m=previous.metadata(owner,False)
    m.update(id=f"{owner}/{SLUG}",title=TITLE,code_file=BOOK)
    return m


def runtime_source():
    body="import numpy as np\nimport pandas as pd\nID='USUBJID'\n"
    body+=previous.extract("v31/model.py",("rank",))
    body+=previous.extract("v39/model.py",("blend",),("PRIMARY_WEIGHT",))
    route=previous.extract("v38/runtime.py",("route",)).replace("V38","V39")
    body+=replace_one(route,"blend(incumbent.loc[ids],head.loc[ids])",
                      "blend(incumbent.loc[ids],head.loc[ids],PRIMARY_WEIGHT)")
    compile(body,"v39_runtime.py","exec")
    return body


def notebook(source,probit_source,engine_source):
    from build_v18 import assemble
    parts=code(v27_notebook(source))
    if sum(c.count(MARKER) for c in parts)!=1 or sum(c.count(OLD_PRINT) for c in parts)!=1:
        raise ValueError("Unexpected V27 scoring boundary")
    panel,ops=previous.sources()
    production=(REPO/"v38_production.py").read_text()
    modules=(("engine",engine_source),("clinical",probit_source),
             ("panel",panel),("ops",ops),("production",production),("runtime",runtime_source()))
    hook=MARKER+"\n"
    for name,body in modules:
        hook+=f"v39_{name}=V27ModuleType('v39_{name}')\n"
        if name=="ops":hook+="v39_ops.panel=v39_panel\n"
        hook+=f"exec(compile({body!r},'v39_{name}.py','exec'),v39_{name}.__dict__)\n"
    hook+="""
if len(v27_trial):
    v39_clinical.torch.set_num_threads(1)
    v39_head=v39_production.load_head(v39_clinical,v39_engine,v39_ops,root,v27_test.STUDYTYPE)
    v27_result=v39_runtime.route(v27_result,v27_test.STUDYTYPE,v39_head)
"""
    parts=[c.replace(MARKER,hook).replace(OLD_PRINT,
        "V39: fixed 50% V27 trial rank + 50% polynomial rank; original registry preserved exactly.") for c in parts]
    return assemble("# V39 • Prespecified 50% polynomial overlay\n"
        "20 fresh registry-proxy folds; six domain holdouts, two with documented structural missingness adapters. "
        "Both paired intervals against V27 and V38 passed; no independent labeled trial validation. "
        "The original pinned reference is run once and two additional polynomial full fits use competition training data. "
        "No OOF data, fitted parameters, or domain-specific proxy repairs are deployed. "
        "The registry is unchanged. Attach pinned SurvivalPFN v0.1 offline version 1.",parts)


class CachedReplay:
    """Read-only replay of original and two repaired namespaces. No fit methods."""
    def __init__(self,cache,signature,overrides):
        self.cache=cache;self.signature=signature;self.overrides=overrides

    def exact(self,a,v):
        sig=self.signature;folder=self.cache/sig;extra=None
        for fit,query,ns,meta in self.overrides:
            if a.equals(fit) and v.equals(query):
                sig=ns;folder=self.cache/"domain_recovery"/sig;extra=meta;break
        path=capture_path(folder,sig,a,v,"exact")
        rec=path.with_suffix(".receipt.json")
        if not path.is_file() or not rec.is_file():
            raise ValueError("Missing exact capture/receipt; no refit permitted: "+str(path))
        base.verified_receipt(rec,sig,path,extra)
        return read_capture(path,v),True,base.search.digest(path)

    def kernel(self,a,v):
        path=self.cache/self.signature/"kernel"/(base.cache_key(self.signature,a,v)+".csv")
        rec=path.with_suffix(".receipt.json")
        if not path.is_file() or not rec.is_file():
            raise ValueError("Missing kernel cache/receipt; no refit permitted: "+str(path))
        info=base.read_json(rec)["info"]
        base.verified_receipt(rec,self.signature,path,dict(info=info))
        x=pd.read_csv(path,dtype={model.ID:str},converters={k:float for k in model.panel.VIEWS}).set_index(model.ID)
        if (not x.index.equals(v) or list(x)!=list(model.panel.VIEWS)
                or not x.apply(lambda s:s.between(0,1)).all().all()
                or set(info["changed"])!=set(model.panel.VIEWS[1:])
                or not all(np.isfinite(z) and 0<=z<=1 for z in info["changed"].values())
                or type(info["cols"]) is not int or type(info["width"]) is not int
                or min(info["cols"],info["width"])<=0):
            raise ValueError("Invalid cached kernel scores")
        return x,info,True,base.search.digest(path)


def repair_core(core,worker):
    signature=base.prior.key_of(core)
    return dict(protocol=second.PROTOCOL,base_signature=signature,base_worker_sha=core["worker_sha"],
        first_signature=second.FIRST_SIGNATURE,repaired_worker_sha=digest(worker),domain=second.DOMAIN,
        missing_columns=list(second.ABSENT),implementation_sha=base.search.digest(Path(second.__file__)),
        policy="source_absent_DK_columns_removed_from_both_estimators")


def validate_manifest(dest,m,core,prior_core,repair):
    sig=base.prior.key_of(repair);original=base.prior.key_of(core)
    namespaces={"exact_default":original,"exact_overrides":{first.DOMAIN:second.FIRST_SIGNATURE,second.DOMAIN:sig},"kernel":original}
    expected=dict(**repair,signature=sig,base_core=core,first_repair_core=prior_core,mode="full",
        draws=m["draws"],capture_hashes=m["capture_hashes"],capture_namespaces=namespaces,result_hashes=m["result_hashes"])
    if base.prior.key_of(m)!=base.prior.key_of(expected):
        raise ValueError("V39 recovery manifest provenance mismatch")
    if type(m["draws"]) is not int or m["draws"]<base.MIN_DRAWS:
        raise ValueError("Insufficient bootstrap draws")
    if (set(m["result_hashes"])!=set(base.FILES) or
        any(base.search.digest(dest/k)!=h for k,h in m["result_hashes"].items())):
        raise ValueError("Changed or incomplete V39 recovered reports")
    expected_keys={"/".join(map(str,k)) for k in base.expected("full")}|{"domain/"+k for k in base.DKEYS}
    if set(m["capture_hashes"])!=expected_keys:
        raise ValueError("Incomplete V39 captured observations")
    return sig


def compare_reports(saved,recomputed):
    for name in base.FILES:
        if name=="choice.json":continue
        a=pd.read_csv(saved/name,dtype={model.ID:str})
        b=pd.read_csv(recomputed/name,dtype={model.ID:str})
        # Historical hit/miss flags are metadata, not model outputs. The
        # recomputed run always reads caches, so only these flags may differ.
        if name in ("folds.csv","domain_holdouts.csv"):
            for key in ("exact_cache","kernel_cache"):
                if not a[key].isin([True,False]).all() or not b[key].eq(True).all():
                    raise ValueError("Invalid cache flags in "+name)
                a=a.drop(columns=key);b=b.drop(columns=key)
        pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=0,atol=1e-12)


def recovery_decision(d):
    return dict(d,protocol=second.PROTOCOL,base_protocol=base.PROTOCOL,
        schema_adapted_domains=[first.DOMAIN,second.DOMAIN],
        note=d["note"]+" Surveys=0 uses the first repaired hazard query schema (19 absent columns as NaN). "
        "Surveys=1 removes exactly five source-absent survey columns from both DK members before fitting. "
        "Both V27 and V39 share the corresponding adapted trial reference; remaining jobs use original workers. "
        "Domain comparisons are structural-missingness adaptations, not pristine replay.")


def verify_inputs(args):
    import peak_reference
    engine=first.base_engine()
    base.protect(args)
    if args.results.resolve()!=RESULTS.resolve():
        raise ValueError("Expected the completed two-domain recovery results")
    for name,h in WRAPPERS.items():
        if h is None or base.search.digest(REPO/name)!=h:
            raise ValueError("Unreviewed production wrapper: "+name)
    p,_,reference=base.v28.load_inputs(args)
    source=checked_source(args.source.read_text())
    core=first.original_core(args,reference,source);sig=base.prior.key_of(core)
    if sig!=first.BASE_SIGNATURE or core["worker_sha"]!=first.BASE_WORKER_SHA:
        raise ValueError("Changed original V39 code, data, or environment")
    prior_core,prior_code=second.first_core(source)
    worker=second.align_worker(fold_source(source));repair=repair_core(core,worker)
    m=base.read_json(args.results/"manifest.json");rsig=validate_manifest(args.results,m,core,prior_core,repair)
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit();module.torch.set_num_threads(1)
    _,flags,audit=model.panel.load(module,engine,args.root,p)
    jobs={name:(a,v) for name,a,v in base.prior.holdouts(flags)}
    if set(jobs)!=base.DKEYS:
        raise ValueError("Unexpected V39 domain jobs")
    a,v=jobs[first.DOMAIN];b,w=jobs[second.DOMAIN]
    if (len(a),len(v),len(b),len(w))!=(890,256,256,890) or set(a)!=set(w) or set(v)!=set(b):
        raise ValueError("Unexpected survey partitions")
    runner=CachedReplay(args.cache,sig,[(a,v,second.FIRST_SIGNATURE,dict(worker_sha=digest(prior_code),domain=first.DOMAIN)),
                                        (b,w,rsig,dict(worker_sha=digest(worker),domain=second.DOMAIN))])
    # The original evaluator recomputes credits, stress and patient bootstrap
    # into a scratch directory only. All 26 receipts must be present.
    with tempfile.TemporaryDirectory(prefix="v39_build_audit_") as tmp,threadpool_limits(limits=1):
        dest=Path(tmp);audit.to_csv(dest/"view_audit.csv",index=False)
        d,hashes=base.evaluate(p,flags,runner,"full",m["draws"],dest)
        if hashes!=m["capture_hashes"]:
            raise ValueError("V39 cache digests disagree with manifest")
        compare_reports(args.results,dest)
    decision=recovery_decision(d)
    if (not previous.same_decision(base.read_json(args.results/"choice.json"),decision)
        or decision["submission_ready"] is not True or decision["promote"] is not False
        or decision["primary_weight"]!=.50):
        raise ValueError("V39 gate failed during independent cache reconstruction")
    return decision,m,module,source


def build(args):
    if not args.acknowledge_exploratory:
        raise ValueError("Explicit --acknowledge-exploratory required")
    dest=UPLOAD.resolve()
    for k,v in vars(args).items():
        if isinstance(v,Path):
            q=v.resolve()
            receipt=(base.ROOT/"submission").resolve()
            if any(q==out or q in out.parents or out in q.parents for out in (dest,receipt)):
                raise ValueError("Output overlaps protected input: "+k)
    decision,m,module,source=verify_inputs(args)
    print("Verified V39 all 26 cached observations, reports and paired bootstrap; no validation refits.",flush=True)
    import peak_reference
    import features as engine
    from v38_production import prepare_inputs
    if args.preflight:
        study=engine.read_table(args.root/"test.csv").set_index(model.ID).STUDYTYPE
        ops=previous.load_ops()
        inputs=prepare_inputs(module,engine,ops,args.root,study)
        if inputs is None:
            print("V39 preflight: no local trial rows; trial kernel skipped.",flush=True)
        else:
            views,y,query=inputs
            with threadpool_limits(limits=1):
                _,_,cols=ops.prepare(module,views,y.index,query)
            print(f"V39 preflight PASS: {len(y)} training patients, {len(query)} trial query, {len(cols)} features; no kernel fit.",flush=True)
    book=notebook(source,peak_reference.probit_source(),(REPO/"features.py").read_text())
    meta=metadata(args.owner)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    if {p.name for p in dest.iterdir()}-{BOOK,"kernel-metadata.json"}:
        raise ValueError("Unexpected files in V39 Kaggle upload folder")
    for name,obj in ((BOOK,book),("kernel-metadata.json",meta)):
        base.atomic_json(dest/name,obj)
    receipt=base.ROOT/"submission";receipt.mkdir(mode=0o700,parents=True,exist_ok=True)
    base.atomic_json(receipt/"build_receipt.json",dict(protocol=second.PROTOCOL,exploratory=True,
        promote=False,submission_ready=True,primary_weight=.5,recovery_signature=m["signature"],
        manifest_sha256=base.search.digest(args.results/"manifest.json"),notebook_sha256=base.search.digest(dest/BOOK),
        kernel=meta["id"],gain=decision["gain_over_v27"],wins=decision["wins"],
        wrappers=WRAPPERS,builder_sha256=base.search.digest(Path(__file__)),
        schema_adapted_domains=decision["schema_adapted_domains"]))
    print(dest,"ready for kaggle kernels push; not submitted.",flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    base.v28.arguments(a);a.set_defaults(results=RESULTS)
    a.add_argument("--cache",type=Path,default=base.ROOT/"cache")
    a.add_argument("--owner",default="simonkosgei")
    a.add_argument("--acknowledge-exploratory",action="store_true")
    a.add_argument("--preflight",action="store_true")
    args=a.parse_args()
    if not args.acknowledge_exploratory:a.error("Explicit --acknowledge-exploratory required")
    os.umask(0o077);build(args)


if __name__=="__main__":main()

"""Finish V39 after the reverse-survey DK training-schema failure.

Keep the original and first-recovery caches byte-for-byte intact. Only the
surveys=1 worker is adapted, with a separate receipt and provenance.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
from threadpoolctl import threadpool_limits

import v39_recover as first
from v24 import replay
from v24.instrument import CAPTURE, checked_source, digest, fold_source, replace_one
from v24.runtime import ID, read_capture, verify
from v39 import __main__ as base
from v39 import model

PROTOCOL = "v39_two_domain_schema_recovery_v2"
DOMAIN = "surveys=1"
FIRST_SIGNATURE = "b93a1410f11e2351c5b0cbb6dd566eb9146f165ba176f2ce6c0a58b98582af6a"
FIRST_IMPLEMENTATION_SHA = "57eca7c76eb02680e8d7f1742beeec7a2e67e8165005e93069b6645d0b037146"
ABSENT = ("qs_SCORE1_bl", "qs_SCORE2_bl", "qs_SCORE5_bl", "qs_SCORE1_chg", "qs_SCORE3_chg")
DK_MARKER = "    dk_ms = dk.members()"
LOG_MARKER = "V39 reverse-survey DK schema repair: "


def align_worker(worker):
    """Subset both DK learners to the original ordered, source-supported columns.

    DK.tables already reindexes the query to the training schema. The original
    Cox2 and ETMartImputed each use self.cols on both fit and predict. Leave all
    preprocessing, hyperparameters, other ensemble members and weights intact.
    """
    hook = f'''
    if not A_dk_tr.columns.is_unique or not A_dk_te.columns.equals(A_dk_tr.columns):
        raise ValueError("Unexpected V39 DK train/query layout")
    if set(dk_ms) != {{"dk_cox", "dk_et"}}:
        raise ValueError("Unexpected V39 DK members")
    _v39_dk_absent = [c for c in dk.DK if c not in A_dk_tr.columns]
    if set(_v39_dk_absent) != set({ABSENT!r}) or len(_v39_dk_absent) != {len(ABSENT)}:
        raise ValueError("Unexpected V39 DK source columns: " + repr(_v39_dk_absent))
    _v39_dk_cols = [c for c in dk.DK if c in A_dk_tr.columns]
    if not _v39_dk_cols or len(set(dk.DK)) != len(dk.DK):
        raise ValueError("Invalid V39 DK column schema")
    for _v39_dk_name, _v39_dk_member in dk_ms.items():
        if (type(_v39_dk_member).__name__ != "Pct" or
            type(_v39_dk_member.inner).__name__ != {{"dk_cox":"Cox2", "dk_et":"ETMartImputed"}}[_v39_dk_name] or
            list(_v39_dk_member.inner.cols) != list(dk.DK)):
            raise ValueError("Unexpected V39 DK estimator layout")
        _v39_dk_member.inner.cols = list(_v39_dk_cols)
    print({LOG_MARKER!r} + repr(_v39_dk_absent), flush=True)
'''
    code = replace_one(worker, DK_MARKER, DK_MARKER+hook.rstrip("\n"))
    compile(code,"v39_reverse_survey_worker.py","exec")
    return code


def first_core(source):
    """Compute, never relabel, the first recovery's exact signature."""
    implementation_sha=base.search.digest(Path(first.__file__))
    if implementation_sha!=FIRST_IMPLEMENTATION_SHA:
        raise ValueError("First recovery implementation changed")
    code=first.align_worker(fold_source(source))
    core=dict(protocol=first.PROTOCOL,base_signature=first.BASE_SIGNATURE,
        base_worker_sha=first.BASE_WORKER_SHA,repaired_worker_sha=digest(code),
        domain=first.DOMAIN,missing_columns=list(first.ABSENT),
        implementation_sha=implementation_sha,policy="query_missing_columns_as_NaN")
    if base.prior.key_of(core)!=FIRST_SIGNATURE:
        raise ValueError("First recovery signature mismatch")
    return core,code


def require_first_cache(original, a, v, cache, code):
    path=replay.capture_path(cache,FIRST_SIGNATURE,a,v,"exact")
    rec=path.with_suffix(".receipt.json")
    k=original.cache/"kernel"/(base.cache_key(original.signature,a,v)+".csv")
    if not all(f.is_file() for f in (path,rec,k,k.with_suffix(".receipt.json"))):
        raise ValueError("Missing successful first-recovery cache; refusing silent refit")
    base.verified_receipt(rec,FIRST_SIGNATURE,path,dict(worker_sha=digest(code),domain=first.DOMAIN))
    read_capture(path,v)


def validate_survey_free_source(folder,engine):
    for name in ("QS1","QS2"):
        raw=pd.read_csv(folder/"train"/f"{name}.csv",dtype=str)
        if raw[engine.VISITS[name][0]].notna().any():
            raise ValueError("Reverse-survey DK source contains observed survey dates")


def repaired_replay(runner,a,v,code,cache,signature):
    path=replay.capture_path(cache,signature,a,v,"exact")
    rec=path.with_suffix(".receipt.json")
    meta=dict(worker_sha=digest(code),domain=DOMAIN)
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    if path.is_file():
        base.verified_receipt(rec,signature,path,meta)
        return read_capture(path,v),True,base.search.digest(path)
    if rec.exists():
        raise ValueError("Missing receipted reverse-survey capture")
    log=path.with_suffix(".log")
    with tempfile.TemporaryDirectory(prefix="v39_reverse_survey_") as tmp:
        folder=Path(tmp)
        replay.write_fold(runner.engine,folder,runner.root,a,v)
        validate_survey_free_source(folder,runner.engine)
        local_bundle=folder/"pfn_bundle";local_bundle.mkdir()
        for name in ("survivalpfn_v0.1.pt","survivalpfn-inference"):
            (local_bundle/name).symlink_to((runner.bundle/name).resolve())
        script=folder/"reference.py";script.write_text(code)
        env=os.environ.copy()
        env.update(NBC_DATA=str(folder),TMPDIR=str(folder),NOVARTIS_PFN_PATH=str(local_bundle),
            NOVARTIS_PFN_RUNTIME=str(folder),V13_V1_REPEATS="10",V13_DH_REPEATS="5",NBC_REPEATS="10")
        with log.open("w") as out:
            out.write(f"{PROTOCOL} domain={DOMAIN} script_sha256={digest(code)}\n");out.flush()
            command=[sys.executable,"-c",
                "import os,runpy,sys,tempfile; tempfile.tempdir=os.getcwd(); "
                "runpy.run_path(sys.argv[1],run_name='__main__')",str(script)]
            job=subprocess.run(command,cwd=folder,env=env,stdout=out,stderr=subprocess.STDOUT)
        lines=log.read_text(errors="replace").splitlines()
        if job.returncode:
            raise RuntimeError(f"V39 reverse-survey replay failed: {lines[-1] if lines else job.returncode}\nSee {log}")
        if sum(line.startswith(LOG_MARKER) for line in lines)!=1:
            raise ValueError("Expected DK schema repair did not execute exactly once")
        frame=read_capture(folder/CAPTURE,v)
        ref=pd.read_csv(folder/"submission.csv",dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
        if not ref.index.is_unique or set(ref.index)!=set(v):
            raise ValueError("Reverse-survey reference IDs mismatch")
        verify(frame,ref.loc[v])
        temp=path.with_suffix(".tmp");temp.write_bytes((folder/CAPTURE).read_bytes());temp.replace(path)
        base.atomic_json(rec,dict(signature=signature,sha256=base.search.digest(path),**meta))
    return frame,False,base.search.digest(path)


class Recovery:
    def __init__(self,original,previous,fit,query,code,cache,signature):
        self.original,self.previous=original,previous
        self.fit,self.query=fit,query
        self.code,self.cache,self.signature=code,cache,signature

    def exact(self,a,v):
        if a.equals(self.fit) and v.equals(self.query):
            return repaired_replay(self.original,a,v,self.code,self.cache,self.signature)
        return self.previous.exact(a,v)

    def kernel(self,a,v):
        return self.original.kernel(a,v)


def run(args):
    import peak_reference
    engine=first.base_engine()
    base.protect(args)
    if args.results.resolve()!=(base.ROOT/"recovered2-full").resolve():
        raise ValueError("Second recovery output must be artifacts/v39/recovered2-full")
    p,_,reference=base.v28.load_inputs(args)
    source=checked_source(args.source.read_text())
    bundle=base.pfn.locate_bundle(args.bundle);base.pfn.verify_bundle(bundle)
    core=first.original_core(args,reference,source);signature=base.prior.key_of(core)
    if signature!=first.BASE_SIGNATURE or core["worker_sha"]!=first.BASE_WORKER_SHA:
        raise ValueError("Original V39 inputs/code/environment changed: "+signature)
    previous_core,previous_code=first_core(source)
    code=align_worker(fold_source(source))
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit();module.torch.set_num_threads(1)
    views,flags,audit=model.panel.load(module,engine,args.root,p)
    jobs={name:(a,v) for name,a,v in base.prior.holdouts(flags)}
    if set(jobs)!=base.DKEYS:
        raise ValueError("Changed V39 domains")
    fa,fv=jobs[first.DOMAIN];a,v=jobs[DOMAIN]
    if (len(fa),len(fv),len(a),len(v))!=(890,256,256,890) or set(fa)!=set(v) or set(fv)!=set(a):
        raise ValueError("Unexpected survey cohort partition")
    original=base.Replayer(engine,args.root,source,bundle,args.cache/signature,signature,module,views,p)
    for _,f,q in base.jobs(p,"full"):
        first.require_existing(original,f,q)
    for name in ("monitored=0","monitored=1"):
        first.require_existing(original,*jobs[name])
    previous_cache=args.cache/"domain_recovery"/FIRST_SIGNATURE
    require_first_cache(original,fa,fv,previous_cache,previous_code)
    for f,q in ((fa,fv),(a,v)):
        path=replay.capture_path(original.cache,signature,f,q,"exact")
        if path.exists() or path.with_suffix(".receipt.json").exists():
            raise ValueError("Unexpected successful original survey capture; review before repair")
    previous=first.Recovery(original,fa,fv,previous_code,previous_cache,FIRST_SIGNATURE)
    repair=dict(protocol=PROTOCOL,base_signature=signature,base_worker_sha=core["worker_sha"],
        first_signature=FIRST_SIGNATURE,repaired_worker_sha=digest(code),domain=DOMAIN,
        missing_columns=list(ABSENT),implementation_sha=base.search.digest(Path(__file__)),
        policy="source_absent_DK_columns_removed_from_both_estimators")
    repair_signature=base.prior.key_of(repair)
    cache=args.cache/"domain_recovery"/repair_signature
    runner=Recovery(original,previous,a,v,code,cache,repair_signature)
    dest=args.results;dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    audit.to_csv(dest/"view_audit.csv",index=False)
    print("Verified V39 base and first recovery signatures; 23 completed observations must use caches.",flush=True)
    print("Reverse-survey DK training-only repair, separate signature:",repair_signature,flush=True)
    with threadpool_limits(limits=1):
        choice,hashes=base.evaluate(p,flags,runner,"full",args.draws,dest)
    choice.update(protocol=PROTOCOL,base_protocol=base.PROTOCOL,schema_adapted_domains=[first.DOMAIN,DOMAIN],
        note=choice["note"]+" Surveys=0 uses the first repaired hazard query schema (19 absent columns as NaN). "
        "Surveys=1 removes exactly five source-absent survey columns from both DK members before fitting. "
        "Both V27 and V39 share the corresponding adapted trial reference; remaining jobs use original workers. "
        "Domain comparisons are structural-missingness adaptations, not pristine replay.")
    base.atomic_json(dest/"choice.json",choice)
    base.atomic_json(dest/"manifest.json",dict(**repair,signature=repair_signature,base_core=core,
        first_repair_core=previous_core,mode="full",draws=args.draws,capture_hashes=hashes,
        capture_namespaces={"exact_default":signature,"exact_overrides":{first.DOMAIN:FIRST_SIGNATURE,DOMAIN:repair_signature},"kernel":signature},
        result_hashes={k:base.search.digest(dest/k) for k in base.FILES}))
    print(json.dumps(choice,indent=2),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    base.v28.arguments(a);a.set_defaults(results=base.ROOT/"recovered2-full")
    a.add_argument("--cache",type=Path,default=base.ROOT/"cache")
    a.add_argument("--bundle",type=Path)
    a.add_argument("--draws",type=int,default=base.MIN_DRAWS)
    args=a.parse_args()
    if args.draws<base.MIN_DRAWS:
        a.error("At least 2000 paired draws required")
    os.umask(0o077);run(args)


if __name__=="__main__":main()

"""Resume V39 after the observed survey-free hazard schema failure.

Original V39 files and original cache signature are immutable. Only the
surveys=0 exact worker has a separately hashed query-schema repair. All
model fits and original gate thresholds remain frozen.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
from threadpoolctl import threadpool_limits

from v24 import replay
from v24.instrument import CAPTURE, checked_source, digest, fold_source, replace_one
from v24.runtime import ID, read_capture, verify
from v39 import __main__ as base
from v39 import model

PROTOCOL = "v39_domain_schema_recovery_v1"
BASE_SIGNATURE = "351908fdde1927400ee7e42cfec7c50f58e6bd13cf21340aa84ec2cbac5605ca"
BASE_WORKER_SHA = "4baf79a1d7e915df85b21e3c85a2b5e8e9136d5119e9f38499edda18e77242ee"
DOMAIN = "surveys=0"
ABSENT = (
    "q_SCORE1_first", "q_SCORE1_mean", "q_SCORE2_first", "q_SCORE2_mean",
    "q_SCORE2_last", "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_first",
    "q_SCORE5_mean", "q_QS1_NET_first", "q_QS1_NET_mean", "q_QS2_NET_first",
    "q_QS2_NET_mean", "q_GLOBAL_RESERVE_mean", "q_GLOBAL_RESERVE_first",
    "q_GLOBAL_RESERVE_last", "q_GLOBAL_RESERVE_delta", "q_ecog_x_symp", "q_ecog_x_res",
)
HAZARD_SELECTION = "    Xte1 = F_te.iloc[idx1][cols].astype(float).values"


def align_worker(worker):
    """Restore exactly the observed absent query columns as missing, not zero.

    No source columns are removed, no query/target information influences
    fitting, and no other missing-column condition is silently accepted.
    """
    hook = f'''    # V39 survey-free domain only: preserve the source-selected hazard schema.
    _v39_absent = [c for c in cols if c not in F_te.columns]
    if not F_te.columns.is_unique or set(_v39_absent) != set({ABSENT!r}):
        raise ValueError("Unexpected V39 survey-free hazard schema: " + repr(_v39_absent))
    if not set(_v39_absent).issubset(F_tr.columns):
        raise ValueError("Missing hazard source columns")
    print("V39 survey-free schema repair: " + repr(_v39_absent), flush=True)
    F_te = F_te.reindex(columns=[*F_te.columns, *_v39_absent])
'''
    code = replace_one(worker, HAZARD_SELECTION, hook + HAZARD_SELECTION)
    compile(code, "v39_survey_domain_worker.py", "exec")
    return code


def original_core(args, reference, source):
    """Exactly the V39 run() signature recipe; do not relabel old receipts."""
    return dict(protocol=base.PROTOCOL, reference=reference,
        train_files=base.prior.train_hashes(base_engine(), args.root),
        worker_sha=digest(fold_source(source)), seeds={k:list(v) for k,v in base.SEEDS.items()},
        config=dict(weights=model.WEIGHTS, ridge=model.RIDGE, kernel_weights=model.KERNEL_WEIGHTS,
            views=list(model.panel.VIEWS), minimum_gain=base.MIN_GAIN, minimum_wins=base.MIN_WINS,
            minimum_draws=base.MIN_DRAWS, minimum_domain_gain=base.MIN_DOMAIN_GAIN,
            maximum_domain_loss=base.MAX_DOMAIN_LOSS, maximum_stress_loss=base.MAX_STRESS_LOSS,
            maximum_kernel_stress_loss=base.MAX_KERNEL_STRESS_LOSS,
            maximum_stress_drift=base.MAX_STRESS_DRIFT),
        versions=base.versions(), pf_checkpoint=base.pfn.PFN_CHECKPOINT, pf_source=base.pfn.PFN_SOURCE,
        dependencies={k:base.search.digest(base.REPO/k) for k in base.DEPS},
        code={q.name:base.search.digest(q) for q in sorted((base.REPO/"v39").glob("*.py"))
              if not q.name.startswith("test_")})


def base_engine():
    import features
    return features


def require_existing(runner, a, v):
    """The 22 successful observations must use the original receipted bytes."""
    path = replay.capture_path(runner.cache, runner.signature, a, v, "exact")
    k = runner.cache/"kernel"/(base.cache_key(runner.signature,a,v)+".csv")
    for f in (path,k):
        if not f.is_file() or not f.with_suffix(".receipt.json").is_file():
            raise ValueError("Missing completed V39 cache; refusing silent refit: " + str(f))


def repaired_replay(runner, a, v, code, cache, signature):
    """Same isolated V24 replay procedure, separately signed adapted worker."""
    path = replay.capture_path(cache, signature, a, v, "exact")
    rec = path.with_suffix(".receipt.json")
    meta = dict(worker_sha=digest(code), domain=DOMAIN)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_file():
        base.verified_receipt(rec, signature, path, meta)
        return read_capture(path,v), True, base.search.digest(path)
    if rec.exists():
        raise ValueError("Missing receipted repaired capture")
    # No alteration of original train/test files, or of other domain caches.
    log = path.with_suffix(".log")
    with tempfile.TemporaryDirectory(prefix="v39_survey_repair_") as tmp:
        folder = Path(tmp)
        replay.write_fold(runner.engine,folder,runner.root,a,v)
        # Domain flags were derived from real observed days. Recheck that no
        # survey-day observation slipped into the held-out proxy query.
        for name in ("QS1", "QS2"):
            raw = pd.read_csv(folder/"test"/f"{name}.csv", dtype=str)
            day = runner.engine.VISITS[name][0]
            if raw[day].notna().any():
                raise ValueError("Repaired query contains observed survey dates")
        local_bundle = folder/"pfn_bundle"
        local_bundle.mkdir()
        for name in ("survivalpfn_v0.1.pt", "survivalpfn-inference"):
            (local_bundle/name).symlink_to((runner.bundle/name).resolve())
        script = folder/"reference.py"
        script.write_text(code)
        env = os.environ.copy()
        env.update(NBC_DATA=str(folder),TMPDIR=str(folder),NOVARTIS_PFN_PATH=str(local_bundle),
                   NOVARTIS_PFN_RUNTIME=str(folder),V13_V1_REPEATS="10",V13_DH_REPEATS="5",
                   NBC_REPEATS="10")
        with log.open("w") as out:
            out.write(f"{PROTOCOL} domain={DOMAIN} script_sha256={digest(code)}\n")
            out.flush()
            command=[sys.executable,"-c",
                "import os,runpy,sys,tempfile; tempfile.tempdir=os.getcwd(); "
                "runpy.run_path(sys.argv[1],run_name='__main__')",str(script)]
            job=subprocess.run(command,cwd=folder,env=env,stdout=out,stderr=subprocess.STDOUT)
        lines=log.read_text(errors="replace").splitlines()
        if job.returncode:
            raise RuntimeError(f"V39 repaired replay failed: {lines[-1] if lines else job.returncode}\nSee {log}")
        if not any(line.startswith("V39 survey-free schema repair: ") for line in lines):
            raise ValueError("Expected schema repair was not executed")
        frame = read_capture(folder/CAPTURE,v)
        ref=pd.read_csv(folder/"submission.csv",dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
        if not ref.index.is_unique or set(ref.index)!=set(v):
            raise ValueError("Repaired reference patient mismatch")
        verify(frame,ref.loc[v])
        temp = path.with_suffix(".tmp")
        temp.write_bytes((folder/CAPTURE).read_bytes());temp.replace(path)
        base.atomic_json(rec,dict(signature=signature,sha256=base.search.digest(path),**meta))
    return frame,False,base.search.digest(path)


class Recovery:
    def __init__(self, runner, fit, query, code, cache, signature):
        self.original=runner
        self.fit,self.query=fit,query
        self.code,self.cache,self.signature=code,cache,signature

    def exact(self,a,v):
        if a.equals(self.fit) and v.equals(self.query):
            return repaired_replay(self.original,a,v,self.code,self.cache,self.signature)
        return self.original.exact(a,v)

    def kernel(self,a,v):
        return self.original.kernel(a,v)


def run(args):
    import peak_reference
    engine=base_engine()
    base.protect(args)
    if args.results.resolve()!=(base.ROOT/"recovered-full").resolve():
        raise ValueError("Recovery must write only artifacts/v39/recovered-full")
    p,_,reference=base.v28.load_inputs(args)
    source=checked_source(args.source.read_text())
    bundle=base.pfn.locate_bundle(args.bundle);base.pfn.verify_bundle(bundle)
    core=original_core(args,reference,source)
    signature=base.prior.key_of(core)
    if signature!=BASE_SIGNATURE or core["worker_sha"]!=BASE_WORKER_SHA:
        raise ValueError("Original V39 inputs/code/environment changed: "+signature)
    code=align_worker(fold_source(source))
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit();module.torch.set_num_threads(1)
    views,flags,audit=model.panel.load(module,engine,args.root,p)
    jobs={name:(a,v) for name,a,v in base.prior.holdouts(flags)}
    if set(jobs)!=base.DKEYS:
        raise ValueError("Changed V39 domains")
    a,v=jobs[DOMAIN]
    if len(a)!=890 or len(v)!=256:
        raise ValueError("Unexpected survey-free cohort counts")
    original=base.Replayer(engine,args.root,source,bundle,args.cache/signature,
                            signature,module,views,p)
    for _,f,q in base.jobs(p,"full"):
        require_existing(original,f,q)
    for name in ("monitored=0","monitored=1"):
        require_existing(original,*jobs[name])
    if replay.capture_path(original.cache,signature,a,v,"exact").exists():
        raise ValueError("Unexpected original successful survey-free capture; review before repair")
    repair=dict(protocol=PROTOCOL,base_signature=signature,base_worker_sha=core["worker_sha"],
        repaired_worker_sha=digest(code),domain=DOMAIN,missing_columns=list(ABSENT),
        implementation_sha=base.search.digest(Path(__file__)), policy="query_missing_columns_as_NaN")
    repair_signature=base.prior.key_of(repair)
    cache=args.cache/"domain_recovery"/repair_signature
    runner=Recovery(original,a,v,code,cache,repair_signature)
    dest=args.results;dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for f in ("choice.json","manifest.json"):
        (dest/f).unlink(missing_ok=True)
    audit.to_csv(dest/"view_audit.csv",index=False)
    print("Verified original V39 signature; 22 completed cache pairs present:",signature,flush=True)
    print("Survey-free hazard repair only, separate signature:",repair_signature,flush=True)
    with threadpool_limits(limits=1):
        choice,hashes=base.evaluate(p,flags,runner,"full",args.draws,dest)
    choice.update(protocol=PROTOCOL,base_protocol=base.PROTOCOL,schema_adapted_domains=[DOMAIN],
        note=(choice["note"]+" Survey-free holdout uses the frozen reference with exactly 19 absent "
              "query hazard columns represented as NaN. Other jobs use the unmodified V39 worker. "
              "This is a documented structural-missingness repair, not a pristine replay."))
    base.atomic_json(dest/"choice.json",choice)
    import json
    base.atomic_json(dest/"manifest.json",dict(**repair,signature=repair_signature,base_core=core,
        mode="full",draws=args.draws,capture_hashes=hashes,
        capture_namespaces={"exact_default":signature,"exact_overrides":{DOMAIN:repair_signature},
                            "kernel":signature},
        result_hashes={k:base.search.digest(dest/k) for k in base.FILES}))
    print(json.dumps(choice,indent=2),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    base.v28.arguments(a)
    a.set_defaults(results=base.ROOT/"recovered-full")
    a.add_argument("--cache",type=Path,default=base.ROOT/"cache")
    a.add_argument("--bundle",type=Path)
    a.add_argument("--draws",type=int,default=base.MIN_DRAWS)
    args=a.parse_args()
    if args.draws<base.MIN_DRAWS:
        a.error("At least 2000 paired draws required")
    os.umask(0o077)
    run(args)


if __name__=="__main__":main()

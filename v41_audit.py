"""V41 source-only family/environment robustness screen on V39 fresh folds."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import v40_audit as audit
import v41_rank as rank
from v20.report import bootstrap

base, verified = audit.base, audit.verified
ROOT = Path("artifacts/v41")
PROTOCOL = "v41_source_family_robust_pairwise_v1"
PRIMARY = "robust_full"
NAMES = ("v27_primary", "v39_primary", "pooled_full", "masked_full", PRIMARY)
CONTROLS = NAMES[2:4]
MIN_GAIN = .001
MAX_INCUMBENT_LOSS = .005
MAX_DOMAIN_LOSS = .01
MAX_STRESS_LOSS = .01
MIN_DRAWS = 2000


def evaluate(p, flags, clinical, jobs, domains, grid, dgrid, mode, draws):
    rows, domains_rows, stress, diag, predictions, domain_predictions = [], [], [], [], [], []
    blocks = {}
    for domain, work, cached in ((False, jobs, grid), (True, domains, dgrid)):
        for key, a, v in work:
            start = perf_counter()
            meta = dict(domain=key) if domain else dict(zip(base.KEYS, key))
            print("domain" if domain else mode, *meta.values(), "starting", flush=True)
            if len(a.intersection(v)) or set(a).union(v) != set(p.index):
                raise ValueError("Invalid held-out split")
            predicted, info = rank.fit_predict(clinical.loc[a], p.loc[a], flags.loc[a], clinical.loc[v])
            # Existing held-out comparators are never supplied to the learner.
            prior = cached[key].loc[v, list(NAMES[:2])]
            x = prior.join(predicted, validate="one_to_one")
            i, j = base.search.pairs(p.loc[v])
            scores = np.column_stack([audit.metrics.credits(i, j, x[c]) for c in NAMES])
            means = dict(zip(NAMES, scores.mean(0)))
            row = dict(**meta, fit_n=len(a), target_n=len(v), pairs=len(i), **means)
            (domains_rows if domain else rows).append(row)
            (domain_predictions if domain else predictions).append(x.assign(**meta))
            diag.extend(dict(scope="domain" if domain else "outer", **meta, **r) for r in info)
            for head in rank.MODES:
                r0 = x[head+"_full"].rank(pct=True)
                c0 = means[head+"_full"]
                for view in rank.VIEWS[1:]:
                    y = x[head+"_"+view]
                    c = float(audit.metrics.credits(i, j, y).mean())
                    stress.append(dict(scope="domain" if domain else "outer", **meta, head=head, view=view,
                                       full=c0, stress=c, gain=c-c0,
                                       drift=float((r0-y.rank(pct=True)).abs().mean())))
            if not domain:
                pos = p.index.get_indexer(v)
                blocks.setdefault(key[0], []).append((pos[i], pos[j], scores))
            print("domain" if domain else mode, *meta.values(), "done",
                  "V27", round(means["v27_primary"],6), "pooled", round(means["pooled_full"],6),
                  "masked", round(means["masked_full"],6), "robust", round(means[PRIMARY],6),
                  f"{perf_counter()-start:.1f}s", flush=True)
    f = pd.DataFrame(rows)
    d = pd.DataFrame(domains_rows, columns=["domain","fit_n","target_n","pairs",*NAMES])
    st = pd.DataFrame(stress)
    summary = f.groupby("split")[list(NAMES)].mean()
    stable = f.groupby(["split","seed"])[list(NAMES)].mean()
    ss = st[st.scope.eq("outer")].groupby(["split","head","view"])[["full","stress","gain","drift"]].mean()
    paired = (bootstrap(p, blocks, list(NAMES), draws) if mode=="full" else
              pd.DataFrame(columns=["split","model","baseline","gain","lower","upper","wins","folds","draws"]))
    gain = {c: (summary[PRIMARY]-summary[c]).to_dict() for c in NAMES[:-1]}
    domain_gain = (d[PRIMARY]-d["pooled_full"]) if len(d) else pd.Series(dtype=float)
    joint = ss.xs(rank.JOINT, level="view").gain.unstack("head")
    lowers = {f"{r.split}:{r.baseline}":float(r.lower) for r in paired.itertuples()}
    full = (mode=="full" and len(f)==20 and len(d)==6 and draws>=MIN_DRAWS
            and set(zip(f.split,f.seed,f.fold))==base.expected("full") and set(d.domain)==base.DKEYS)
    checks = dict(full_grid=full,
        gain_over_controls=all(v>=MIN_GAIN for c in CONTROLS for v in gain[c].values()),
        incumbent_noninferiority=all(v>=-MAX_INCUMBENT_LOSS for v in gain["v27_primary"].values()),
        seed_consistency=all((stable[PRIMARY]-stable[c]>0).all() for c in CONTROLS),
        conditional_intervals=full and all(lowers.get(f"{s}:{c}",-1)>0 for s in summary.index for c in CONTROLS),
        domain_transport=full and domain_gain.mean()>=0 and domain_gain.min()>=-MAX_DOMAIN_LOSS,
        joint_stress=(joint.robust.ge(-MAX_STRESS_LOSS)&joint.robust.ge(joint.pooled)).all())
    checks = {k:bool(v) for k,v in checks.items()}
    decision = dict(protocol=PROTOCOL, mode=mode, folds=len(f), domain_holdouts=len(d),
        checks=checks, research_signal=all(checks.values()), promote=False, submission_ready=False,
        incumbent="V27", gain=gain, conditional_lower=lowers,
        domain_mean_gain=float(domain_gain.mean()) if len(d) else None,
        domain_worst_gain=float(domain_gain.min()) if len(d) else None,
        joint_stress=joint.to_dict(),
        note="Reused labeled registry patients, not independent trial validation. No production head or "
        "test-driven model selection. Stress masks only the new clinical head, not V27/V39. "
        "Two domain comparator references use V39 documented schema adapters.")
    reports = {"folds.csv":f, "summary.csv":summary.reset_index(), "stability.csv":stable.reset_index(),
        "paired.csv":paired, "domain_holdouts.csv":d, "stress_folds.csv":st,
        "stress_summary.csv":ss.reset_index(), "fit_diagnostics.csv":pd.DataFrame(diag),
        "oof.csv":pd.concat(predictions).reset_index(),
        "domain_oof.csv":pd.concat(domain_predictions).reset_index() if domain_predictions else
            pd.DataFrame(columns=[audit.ID,*NAMES,"domain"])}
    print(summary.round(6).to_string(), flush=True)
    print(json.dumps(decision,indent=2), flush=True)
    return reports, decision


def run(args):
    dest = args.dest.resolve()
    if ROOT.resolve() not in dest.parents:
        raise ValueError("V41 output must be under artifacts/v41")
    for name, path in vars(args).items():
        if name=="dest" or not isinstance(path,Path): continue
        q=path.resolve()
        if q==dest or q in dest.parents or dest in q.parents:
            raise ValueError("V41 destination overlaps "+name)
    _, manifest, _, _ = verified.verify_inputs(args)
    print("Verified V39 cache provenance; fitting new lightweight source-only clinical heads.", flush=True)
    p, flags, views = audit.load_covariates(args.root,"train")
    if base.prior.train_hashes(audit.engine,args.root)!=manifest["base_core"]["train_files"]:
        raise ValueError("Training data changed during verification")
    jobs = list(base.jobs(p,args.mode))
    alljobs = list(base.jobs(p,"full"))
    domains = list(base.prior.holdouts(flags)) if args.mode=="full" else []
    grid = audit.read_grid(args.results/"oof.csv",p,alljobs)
    dgrid = audit.read_grid(args.results/"domain_oof.csv",p,domains,True) if domains else {}
    with threadpool_limits(limits=1):
        reports, decision = evaluate(p,flags,views["clinical"],jobs,domains,grid,dgrid,args.mode,args.draws)
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    inputs = dict(protocol=PROTOCOL,mode=args.mode,draws=args.draws,
        v39_signature=manifest["signature"], v39_manifest_sha256=base.search.digest(args.results/"manifest.json"),
        train_hashes=manifest["base_core"]["train_files"], config=rank.CONFIG,
        code={q.name:base.search.digest(q) for q in (Path(__file__),Path(rank.__file__),Path(audit.__file__))})
    with tempfile.TemporaryDirectory(dir=dest,prefix=".v41_") as tmp:
        t=Path(tmp)
        for name, table in reports.items(): table.to_csv(t/name,index=False)
        base.atomic_json(t/"choice.json",decision)
        names=[*reports,"choice.json"]
        base.atomic_json(t/"manifest.json",dict(**inputs,signature=base.prior.key_of(inputs),
                             result_hashes={n:base.search.digest(t/n) for n in names}))
        (dest/"manifest.json").unlink(missing_ok=True)
        for name in (*names,"manifest.json"): (t/name).replace(dest/name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","quick","full"))
    base.v28.arguments(p);p.set_defaults(results=verified.RESULTS)
    p.add_argument("--cache",type=Path,default=base.ROOT/"cache")
    p.add_argument("--dest",type=Path)
    p.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=p.parse_args()
    if args.draws<MIN_DRAWS: p.error("At least 2000 draws required")
    if args.dest is None: args.dest=ROOT/args.mode
    os.umask(0o077)
    run(args)

if __name__=="__main__": main()

"""Fixed V20 shrinkage toward V27 on the actual registry route; no new fits."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import features
from v20 import search
from v20.inference import COMPACT, check_scores, weighted_ranks
from v20.report import bootstrap

PROTOCOL = "v45_fixed_registry_shrinkage_screen_v1"
WEIGHT = .20
V20_WEIGHTS = {"registry": .46, COMPACT: .54}
NAMES = ("v27_registry", "registry", "compact", "v19_blend_30", "v20", "v45_primary")
AXES = ("monitored", "surveys", "therapy2")
MIN_PAIRS = 100
MIN_SUPPORTED_FOLDS = 10
MIN_GAIN = .002
MIN_WINS = 12
MAX_STRATUM_LOSS = .005
MIN_DRAWS = 2000
KEYS = search.KEYS


def candidate(reference, components):
    if not reference.index.equals(components.index):
        raise ValueError("Registry reference/component alignment failed")
    check_scores(reference.to_frame("reference"))
    v20 = weighted_ranks(components, V20_WEIGHTS)
    return ((1-WEIGHT)*reference.rank(pct=True) + WEIGHT*v20.rank(pct=True)).round(12)


def route(reference, study, components):
    """Research-only rule: exact numerical parity of the existing V27 trial scores."""
    if (not study.index.is_unique or study.index.hasnans or not reference.index.is_unique
            or set(study.index) != set(reference.index) or not study.isin([1, 2]).all()):
        raise ValueError("Invalid study routing")
    check_scores(reference.to_frame("reference"))
    reg = study.index[study.eq(2)]
    if not components.index.is_unique or set(components.index) != set(reg):
        raise ValueError("Unexpected registry component IDs")
    result = reference.copy().astype(float)
    if len(reg):
        result.loc[reg] = candidate(reference.loc[reg], components.loc[reg])
    trial = study.index[study.eq(1)]
    if not result.loc[trial].equals(reference.loc[trial].astype(float)):
        raise ValueError("V27 trial changed")
    check_scores(result.to_frame("prediction"))
    return result


def controls(b):
    x = b.frame
    return pd.DataFrame(dict(v27_registry=x.reference, registry=x.registry, compact=x[COMPACT],
                             v19_blend_30=x.blend_30, v20=weighted_ranks(x, V20_WEIGHTS),
                             v45_primary=candidate(x.reference, x)), index=x.index)


def read_choice(path, oof, train):
    d = json.loads(path.read_text())
    if (d.get("protocol") != "exploratory_cached_oof_v20" or d.get("reference_sha") != search.REFERENCE_SHA
            or d.get("candidate") != "rc_046" or d.get("weights") != V20_WEIGHTS
            or d.get("promote") is not True or d.get("oof_sha256") != search.digest(oof)
            or d.get("train_sha256") != search.digest(train)):
        raise ValueError("Frozen V20 choice/provenance mismatch")
    if set(d.get("score", {})) != set(search.SEEDS) or not np.isfinite(list(d["score"].values())).all():
        raise ValueError("Invalid frozen V20 scores")
    return d


def data_flags(root, p):
    """Same registry-only collection flags as V40; never use test covariates."""
    raw = features.read_table(root/"train.csv").set_index(features.ID)
    if not raw.index.equals(p.index) or not raw.STUDYTYPE.eq(2).all():
        raise ValueError("Invalid labeled source cohort")
    counts = {}
    for name, (day, _) in features.VISITS.items():
        t = features.read_table(root/"train"/f"{name}.csv")
        if not t[features.ID].isin(p.index).all() or set(features.TARGETS + ["STUDYTYPE"]).intersection(t):
            raise ValueError(f"Invalid source side table: {name}")
        counts[name] = t.groupby(features.ID)[day].nunique().reindex(p.index, fill_value=0)
    return pd.DataFrame(dict(monitored=counts['VS'].ge(3)&counts['ECG'].ge(2)&counts['ECOG'].ge(2),
                             surveys=counts['QS1'].gt(0)|counts['QS2'].gt(0),
                             therapy2=raw.THERAPY2.eq(1)), index=p.index)


def mask_rows(b, flags, credit):
    masks = {"early": b.early, "late": ~b.early}
    for axis in AXES:
        g = flags.loc[b.frame.index, axis].to_numpy(bool)
        a, z = g[b.i], g[b.j]
        masks.update({axis+"=0": ~a & ~z, axis+"=1": a & z, axis+":mixed": a != z})
        if not np.all(sum(m.astype(int) for m in list(masks.values())[-3:]) == 1):
            raise ValueError("Pair partition failed")
    for label, mask in masks.items():
        n = int(mask.sum())
        if not n:
            scores = {name: np.nan for name in NAMES}
        else:
            scores = dict(zip(NAMES, credit[mask].mean(axis=0)))
        yield dict(zip(KEYS, b.key), stratum=label, pairs=n, supported=n>=MIN_PAIRS, **scores)


def summarize_strata(detail):
    rows = []
    for (split, label), g in detail.groupby(["split", "stratum"], sort=True):
        x = g.loc[g.supported]
        scores = x[list(NAMES)].mean().to_dict()
        rows.append(dict(split=split, stratum=label, folds_present=len(g), supported_folds=len(x),
                         pairs=int(g.pairs.sum()), supported_pairs=int(x.pairs.sum()),
                         **scores, gain=float(scores["v45_primary"]-scores["v27_registry"]),
                         gain_over_v19_blend30=float(scores["v45_primary"]-scores["v19_blend_30"])))
    return pd.DataFrame(rows)


def gate(summary, stable, folds, paired, strata, draws):
    delta = summary.v45_primary-summary.v27_registry
    seed_gain = stable.v45_primary-stable.v27_registry
    wins = folds.assign(win=folds.v45_primary>folds.v27_registry).groupby("split").win.sum()
    lower = paired.loc[paired.baseline.eq("v27_registry")].set_index("split").lower
    group = strata.loc[~strata.stratum.isin(["early", "late"])]
    supported = group.loc[group.supported_folds.ge(MIN_SUPPORTED_FOLDS)]
    expected = {(s, n, k) for s, ns in search.SEEDS.items() for n in ns for k in range(1, 6)}
    full_grid = len(folds)==len(expected) and set(folds[KEYS].itertuples(index=False, name=None))==expected
    support = len(supported)==2*len(AXES)*3
    checks = dict(full_grid=full_grid, material_gain=bool(delta.ge(MIN_GAIN).all()),
                  seed_consistency=bool(len(seed_gain)==6 and seed_gain.gt(0).all()),
                  fold_consistency=bool(wins.ge(MIN_WINS).all()),
                  conditional_intervals=bool(draws>=MIN_DRAWS and len(lower)==2 and lower.gt(0).all()
                      and paired.loc[paired.baseline.eq("v27_registry"), "draws"].ge(MIN_DRAWS).all()),
                  stratum_support=bool(support),
                  stratum_noninferiority=bool(support and supported.gain.ge(-MAX_STRATUM_LOSS).all()))
    return dict(protocol=PROTOCOL, folds=len(folds), incumbent="V27", weight=WEIGHT,
                v20_weights=V20_WEIGHTS, checks=checks, screen_ready=all(checks.values()),
                promote=False, submission_ready=False, fresh_registry_validation_required=True,
                gain_over_v27=delta.to_dict(), gain_over_v20=(summary.v45_primary-summary.v20).to_dict(),
                gain_over_v19_blend30=(summary.v45_primary-summary.v19_blend_30).to_dict(),
                wins={k:int(v) for k,v in wins.items()}, conditional_lower=lower.to_dict(),
                seed_gain={f"{s}/{n}":float(v) for (s,n),v in seed_gain.items()},
                supported_strata=len(supported),
                worst_supported_stratum_gain=float(supported.gain.min()) if len(supported) else None,
                note="Actual registry routing on reused V19 held-out folds, including documented fold adapters. V20 selected on these outcomes; no independent validation. Strata are within-fold pair slices, not domain-exclusion refits. V27 trial remains unmodified. No production notebook or automatic submission.")


def evaluate(p, blocks, flags, choice, draws):
    if not flags.index.equals(p.index) or tuple(flags)!=AXES or flags.isna().any().any() or not flags.isin([True, False]).all().all():
        raise ValueError("Invalid source cohort flags")
    rows, slices, by_split = [], [], {}
    for b in blocks:
        x = controls(b)
        check_scores(x)
        a, z = x.to_numpy()[b.i], x.to_numpy()[b.j]
        credit = (a>z).astype(float) + .5*(a==z)
        pos = p.index.get_indexer(x.index)
        if (pos<0).any():
            raise ValueError("Unexpected evaluation patients")
        by_split.setdefault(b.key[0], []).append((pos[b.i], pos[b.j], credit))
        scores = dict(zip(NAMES, credit.mean(axis=0)))
        rows.append(dict(zip(KEYS,b.key), pairs=len(b.i), **scores))
        slices.extend(mask_rows(b, flags, credit))
        print(f"registry {b.key[0]} {b.key[1]} {b.key[2]} V27 {scores['v27_registry']:.6f} V20 {scores['v20']:.6f} V45 {scores['v45_primary']:.6f}", flush=True)
    folds = pd.DataFrame(rows)
    summary = folds.groupby("split")[list(NAMES)].mean()
    if set(summary.index)!=set(choice["score"]) or not np.allclose(summary.v20, pd.Series(choice["score"]).loc[summary.index], atol=1e-12, rtol=0):
        raise ValueError("Frozen V20 score reconstruction failed")
    stable = folds.groupby(["split", "seed"])[list(NAMES)].mean()
    strata_folds = pd.DataFrame(slices)
    strata = summarize_strata(strata_folds)
    paired = (bootstrap(p, by_split, list(NAMES), draws) if draws else
              pd.DataFrame(columns=["split","model","baseline","gain","lower","upper","wins","folds","draws"]))
    decision = gate(summary, stable, folds, paired, strata, draws)
    reports = {"folds.csv": folds, "summary.csv":summary.reset_index(), "stability.csv":stable.reset_index(),
               "paired.csv":paired, "domain_pair_folds.csv":strata_folds, "domain_pair_summary.csv":strata}
    return reports, decision


def run(root, oof, choice_file, reference, dest, draws):
    if draws<0:
        raise ValueError("Negative bootstrap draws")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("choice.json", "manifest.json"):
        (dest/name).unlink(missing_ok=True)
    train = root/"train.csv"
    choice = read_choice(choice_file, oof, train)
    p, blocks = search.load_blocks(oof, train)
    search.verify_reference(blocks, search.reference_weights(reference))
    flags = data_flags(root, p)
    inputs = {str(path):search.digest(path) for path in [oof, choice_file, reference, train,
                    *(root/"train"/f"{k}.csv" for k in features.VISITS)]}
    print(f"Verified frozen V20 choice and V19 reference; {len(p)} genuine registry patients, {len(blocks)} held-out folds; no fits.",flush=True)
    reports, decision = evaluate(p, blocks, flags, choice, draws)
    if any(search.digest(path)!=sha for path,sha in inputs.items()):
        raise ValueError("Inputs changed during evaluation")
    for name, frame in reports.items():
        frame.to_csv(dest/name,index=False)
    manifest = dict(protocol=PROTOCOL, input_sha256=inputs, patients=len(p), draws=draws,
                    code_sha256={str(f):search.digest(f) for f in [Path(__file__),Path(search.__file__),
                        Path(features.__file__),Path(__file__).resolve().parent.parent/"v20"/"report.py",
                        Path(__file__).resolve().parent.parent/"v20"/"inference.py"]},
                    output_sha256={name:search.digest(dest/name) for name in reports})
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
    tmp = dest/"choice.tmp"
    tmp.write_text(json.dumps(decision,indent=2,allow_nan=False))
    tmp.replace(dest/"choice.json")
    print(reports["summary.csv"].to_string(index=False),"\n",json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["screen"],nargs="?",default="screen")
    parser.add_argument("--root",type=Path,default=Path("data/raw"))
    parser.add_argument("--oof",type=Path,default=Path("artifacts/v19/full/oof.csv"))
    parser.add_argument("--choice",type=Path,default=Path("artifacts/v20/full/choice.json"))
    parser.add_argument("--reference",type=Path,default=Path("artifacts/research/peak/novartis-bc-v13-peak-072.py"))
    parser.add_argument("--dest",type=Path,default=Path("artifacts/v45/screen"))
    parser.add_argument("--draws",type=int,default=2000)
    args=parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args.root,args.oof,args.choice,args.reference,args.dest,args.draws)


if __name__=="__main__":
    main()

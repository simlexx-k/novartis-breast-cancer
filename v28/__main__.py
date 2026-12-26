"""Evaluate one fixed V28 correction using only the completed V27 exact captures."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v20.report import bootstrap
from v23 import __main__ as prior
from v24.replay import capture_path
from v24.runtime import read_capture
from v26 import __main__ as v26
from v26 import metrics
from v27 import __main__ as v27
from .runtime import ID, HAZARD, DK, WEIGHTS, blend

PROTOCOL = "v28_fixed_hazard_dk_diversification_v1"
DEFAULT_DEST = Path("artifacts/v28/full")
MIN_GAIN = .001
MIN_WINS = 12
MIN_DRAWS = 2000
COLUMNS = ("trial_reference", "v27_primary", "hazard", "dk", "v28_primary")
BOOT_COLUMNS = ("trial_reference", "v27_primary", "v28_primary")
FILES = ("choice.json", "folds.csv", "summary.csv", "paired.csv", "oof.csv",
         "pair_errors.csv", "pair_error_summary.csv")
EXPECTED = {(s, n, k) for s, seeds in search.SEEDS.items() for n in seeds for k in range(1, 6)}


def code_hashes():
    return {p.name: search.digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            if not p.name.startswith("test_")}


def arguments(a):
    v27.arguments(a)
    a.add_argument("--v27-results", type=Path, default=Path("artifacts/v27/full"))
    a.add_argument("--results", type=Path, default=DEFAULT_DEST)


def load_inputs(args):
    # Use V27's complete preexisting provenance validators. No fitting or PFN
    # checkpoint loading: a missing/changed cache is a hard error.
    import features as engine
    p, records, core27, _ = v27.audit_inputs(engine, args.root, args.source, args.oof,
        args.choice, args.v23_results, args.v23_cache, args.v24_results, args.v24_cache,
        args.v25_results, args.v26_results)
    v27.validate_result(args.screen_result, core27, "screen")
    quick = v27.validate_result(args.quick_result, core27, "quick")
    full = v27.validate_result(args.v27_results, core27, "full")
    v27.verify_exact_hashes(quick, records, p, args.v24_cache, "quick")
    v27.verify_exact_hashes(full, records, p, args.v24_cache, "full")
    blocks = [b for b, _ in records]
    old = v26.read_grid(args.v27_results / "oof.csv", v27.COLUMNS, blocks)
    folds = pd.read_csv(args.v27_results / "folds.csv").set_index(search.KEYS)
    exact = []
    for b in blocks:
        v = b.frame.index
        a = p.index[~p.index.isin(v)]
        path = capture_path(args.v24_cache, core27["v24_signature"], a, v, "exact")
        label = "/".join(map(str, b.key))
        if search.digest(path) != full["exact_capture_hashes"][label]:
            raise ValueError("Changed exact capture: " + label)
        f = read_capture(path, v)
        r = v27.risk_scores(f.reference, f[v27.HEAD])
        v26.exact(r, old[b.key], "V27 incumbent " + label)
        actual = metrics.credits(b.i, b.j, r).mean(0)
        if not np.allclose(actual, folds.loc[b.key, list(v27.COLUMNS)].to_numpy(float),
                           rtol=0, atol=1e-12):
            raise ValueError("V27 incumbent C-index mismatch: " + label)
        exact.append((b, f))
    core = dict(protocol=PROTOCOL, weights=WEIGHTS, min_gain=MIN_GAIN, min_wins=MIN_WINS,
        min_draws=MIN_DRAWS, v27_signature=full["signature"],
        v27_manifest_sha256=search.digest(args.v27_results / "manifest.json"),
        v27_oof_sha256=search.digest(args.v27_results / "oof.csv"),
        exact_capture_hashes=full["exact_capture_hashes"], code=code_hashes())
    return p, exact, core


def scores(f):
    incumbent = v27.risk_scores(f.reference, f[v27.HEAD]).v27_primary
    return pd.DataFrame(dict(trial_reference=f.reference, v27_primary=incumbent,
        hazard=f[HAZARD], dk=f[DK], v28_primary=blend(incumbent, f[HAZARD], f[DK])),
        index=f.index).loc[:, list(COLUMNS)]


def gate(folds, paired, draws):
    keys = set(zip(folds.split, folds.seed, folds.fold))
    if len(folds) != 30 or keys != EXPECTED or not np.isfinite(folds[list(COLUMNS)].to_numpy(float)).all():
        raise ValueError("V28 requires a complete 30-fold exact grid")
    if not folds[list(COLUMNS)].apply(lambda c: c.between(0, 1)).all().all():
        raise ValueError("Invalid fold scores")
    diff = folds.assign(gain=folds.v28_primary - folds.v27_primary)
    gain = diff.groupby("split").gain.mean()
    seeds = diff.groupby(["split", "seed"]).gain.mean()
    wins = diff.groupby("split").gain.agg(lambda s: int((s > 0).sum()))
    lowers = {}
    if paired is not None:
        for s in search.SEEDS:
            z = paired.loc[paired.split.eq(s) & paired.baseline.eq("v27_primary")]
            if len(z) != 1:
                raise ValueError("Missing unique V27 paired comparison")
            r = z.iloc[0]
            if (not np.isfinite([r.gain, r.lower, r.upper, r.draws]).all()
                    or not np.isclose(r.gain, gain[s], rtol=0, atol=1e-12)
                    or int(r.wins) != wins[s] or int(r.folds) != 15
                    or r.lower > r.upper or r.draws > draws):
                raise ValueError("Paired comparison does not match folds")
            if r.draws >= MIN_DRAWS:
                lowers[s] = float(r.lower)
    checks = dict(full_grid=True, material_gain=bool(gain.ge(MIN_GAIN).all()),
        seed_consistency=bool(seeds.gt(0).all()), fold_consistency=bool(wins.ge(MIN_WINS).all()),
        conditional_intervals=draws >= MIN_DRAWS and set(lowers) == set(search.SEEDS)
            and min(lowers.values(), default=-1) > 0)
    return dict(protocol=PROTOCOL, mode="full", folds=len(folds), weights=WEIGHTS,
        promote=bool(all(checks.values())), checks=checks, gain=gain.to_dict(),
        wins={s: int(w) for s,w in wins.items()}, conditional_lower=lowers,
        seed_gain={f"{s}/{n}": float(z) for (s,n),z in seeds.items()},
        note="Fixed V28 candidate on reused registry outcomes with exact trial routing; conditional intervals are exploratory, not independent trial validation.")


def fold_results(p, exact):
    rows, predictions, pair_rows, boot = [], [], [], {}
    for b, f in exact:
        start = perf_counter()
        if not f.index.equals(b.frame.index):
            raise ValueError("V28 exact fold IDs misaligned")
        sc = scores(f)
        c = metrics.credits(b.i, b.j, sc)
        pos = p.index.get_indexer(sc.index)
        if (pos < 0).any():
            raise ValueError("Unknown held-out patient")
        s, n, k = b.key
        meta = dict(split=s, seed=n, fold=k)
        rows.append(dict(**meta, pairs=len(b.i), **dict(zip(COLUMNS, c.mean(0)))))
        predictions.append(sc.assign(**meta))
        boot.setdefault(s, []).append((pos[b.i], pos[b.j],
                                      c[:, [COLUMNS.index(x) for x in BOOT_COLUMNS]]))
        base, candidate = c[:, COLUMNS.index("v27_primary")], c[:, -1]
        r = sc.v27_primary.rank(pct=True).to_numpy()
        near = np.abs(r[b.i] - r[b.j]) <= .05
        for window, mask in (("all", np.ones(len(b.i), bool)), ("near", near),
                             ("other", ~near), ("early", b.early), ("late", ~b.early)):
            if not mask.any():
                continue
            delta = candidate[mask] - base[mask]
            pair_rows.append(dict(**meta, window=window, pairs=int(mask.sum()),
                share=float(mask.mean()), v27=float(base[mask].mean()),
                v28=float(candidate[mask].mean()), gain=float(delta.mean()),
                rescue=float(np.maximum(delta, 0).mean()), damage=float(np.maximum(-delta, 0).mean())))
        print("full", s, n, k, "cache", "V27", round(base.mean(), 6),
              "V28", round(candidate.mean(), 6), "gain", round((candidate-base).mean(), 6),
              f"{perf_counter()-start:.1f}s", flush=True)
    return pd.DataFrame(rows), pd.concat(predictions), pd.DataFrame(pair_rows), boot


def evaluate(p, exact, draws, dest):
    folds, predictions, errors, boot = fold_results(p, exact)
    summary = folds.groupby("split")[list(COLUMNS)].mean()
    paired = bootstrap(p, boot, list(BOOT_COLUMNS), draws) if draws else None
    decision = gate(folds, paired, draws)
    folds.to_csv(dest / "folds.csv", index=False)
    predictions.to_csv(dest / "oof.csv", index_label=ID)
    summary.to_csv(dest / "summary.csv")
    errors.to_csv(dest / "pair_errors.csv", index=False)
    errors.groupby(["split", "window"]).agg(folds=("gain", "size"), pairs=("pairs", "sum"),
        mean_share=("share", "mean"), v27=("v27", "mean"), v28=("v28", "mean"),
        gain=("gain", "mean"), rescue=("rescue", "mean"), damage=("damage", "mean")
        ).to_csv(dest / "pair_error_summary.csv")
    if paired is not None:
        paired.to_csv(dest / "paired.csv", index=False)
    else:
        (dest / "paired.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(), flush=True)
    print(json.dumps(decision, indent=2), flush=True)
    return decision


def validate_result(dest, core, p, exact):
    manifest = json.loads((dest / "manifest.json").read_text())
    decision = json.loads((dest / "choice.json").read_text())
    hashes = manifest["result_hashes"]
    if (any(manifest.get(k) != v for k, v in core.items())
            or manifest["signature"] != prior.key_of(core)
            or set(hashes) != set(FILES) or any(search.digest(dest / k) != h for k,h in hashes.items())
            or manifest["draws"] < MIN_DRAWS):
        raise ValueError("Changed or incomplete V28 evaluation")
    blocks = [b for b, _ in exact]
    grid = v26.read_grid(dest / "oof.csv", COLUMNS, blocks)
    saved = pd.read_csv(dest / "folds.csv", converters={c: float for c in COLUMNS})
    if len(saved) != 30 or set(zip(saved.split, saved.seed, saved.fold)) != EXPECTED:
        raise ValueError("Invalid V28 saved fold grid")
    by = saved.set_index(search.KEYS)
    boot = {}
    for b, f in exact:
        sc = scores(f)
        v26.exact(sc, grid[b.key], "V28 " + str(b.key))
        c = metrics.credits(b.i, b.j, sc)
        pos = p.index.get_indexer(sc.index)
        if (pos < 0).any():
            raise ValueError("Unknown held-out patient")
        boot.setdefault(b.key[0], []).append((pos[b.i], pos[b.j],
            c[:, [COLUMNS.index(x) for x in BOOT_COLUMNS]]))
        if (int(by.loc[b.key, "pairs"]) != len(c)
                or not np.allclose(c.mean(0), by.loc[b.key, list(COLUMNS)].to_numpy(float),
                                   rtol=0, atol=1e-12)):
            raise ValueError("V28 saved fold score differs")
    summary = saved.groupby("split")[list(COLUMNS)].mean()
    report = pd.read_csv(dest / "summary.csv", index_col="split")
    if (not report.index.equals(summary.index) or list(report) != list(summary)
            or not np.allclose(report.to_numpy(), summary.to_numpy(), rtol=0, atol=1e-12)):
        raise ValueError("V28 summary differs")
    paired = pd.read_csv(dest / "paired.csv")
    fresh = gate(saved, paired, manifest["draws"])
    if not fresh["promote"]:
        raise ValueError("V28 did not pass its fixed promotion gate")
    # Reproduce the paired intervals, not only their saved file digests.
    with threadpool_limits(limits=1):
        rebuilt = bootstrap(p, boot, list(BOOT_COLUMNS), manifest["draws"])
    keys = ["split", "baseline"]
    if paired.duplicated(keys).any() or rebuilt.duplicated(keys).any():
        raise ValueError("Duplicate paired comparison")
    a, b = paired.set_index(keys).sort_index(), rebuilt.set_index(keys).sort_index()
    nums = ["gain", "lower", "upper", "wins", "folds", "draws"]
    if (not a.index.equals(b.index) or not np.allclose(a[nums], b[nums], rtol=0, atol=1e-12)):
        raise ValueError("V28 paired bootstrap reconstruction differs")
    if (fresh["checks"] != decision.get("checks") or decision.get("protocol") != PROTOCOL
            or decision.get("weights") != WEIGHTS or decision.get("mode") != "full"
            or decision.get("folds") != 30 or not decision.get("promote")
            or not fresh["promote"]):
        raise ValueError("V28 did not pass its fixed promotion gate")
    return manifest


def check_dest(args):
    # Keep all upstream evaluation directories and captures read-only.
    dest = args.results.resolve()
    for name in ("screen_result", "quick_result", "v27_results", "v26_results",
                 "v25_results", "v24_results", "v24_cache", "v23_results", "v23_cache", "root",
                 "oof", "choice", "source"):
        q = getattr(args, name).resolve()
        if dest == q or q in dest.parents or dest in q.parents:
            raise ValueError("V28 results overlap upstream path: " + name)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode", choices=("full",))
    arguments(a)
    a.add_argument("--draws", type=int, default=MIN_DRAWS)
    args = a.parse_args()
    if args.draws < MIN_DRAWS:
        a.error("V28 full requires at least 2000 paired draws")
    os.umask(0o077)
    check_dest(args)
    p, exact, core = load_inputs(args)
    print("Verified all 30 V27 exact captures and incumbent OOF scores; no new fits.", flush=True)
    dest = args.results
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("choice.json", "manifest.json"):
        (dest / name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        decision = evaluate(p, exact, args.draws, dest)
    (dest / "choice.json").write_text(json.dumps(decision, indent=2))
    manifest = dict(**core, signature=prior.key_of(core), draws=args.draws,
                    result_hashes={k: search.digest(dest / k) for k in FILES})
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

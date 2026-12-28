"""Run V63 Latent-Subgroup Mixture Survival benchmark, ablations, and complementarity."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold

from .mixture import GammaFrailtyWeibull, LatentMixtureAFT, NewtonBoostedMixture, SingleAFT
from .panel import FitFoldScaler, LABELS, MEAS_CLIN, MEAS_NO_QS, load_panel

GRIDS = {
    "v46": {"registry_a": [8101, 9203], "registry_b": [10301, 11411]},
    "v61": {"fresh_a": [49157, 50177], "fresh_b": [51193, 52201]},
}
V46_CACHE_DIR = Path("artifacts/v46/cache/1f99cf7403fe7fe091b86f7c92d2bbb43a3d0191ce0691308e1030fdd3e9d5b4")
V46_FULL_DIR = Path("artifacts/v46/full")
V61_FULL_DIR = Path("artifacts/v61/full")

# Clean domain-invariant clinical feature set (no sparse codes, no QRS/PR, no visit counts, no miss flags)
CLIN_BASE = [
    "p_age", "p_premeno", "p_denovo", "p_logdx", "p_meta", "p_loc",
    "p_metaloc1", "p_metaloc2", "p_metaloc3", "p_metaloc4", "p_metaloc5", "p_metaloc6",
    "p_nmeta", "p_rec1", "p_rec2", "p_rec3", "p_grade", "p_ther1", "p_ther3",
    "m_n", "m_reas_prog", "m_resp4", "m_set3",
    "x_med_end_r1", "x_med_start_r1", "x_med_first_r1", "x_rad_end_r1", "x_sur_r1",
    "x_dx_recur_r1", "x_prog_end_r1", "x_adj_end_r1", "x_cls5_end_r1",
    "e_ECOG_base", "e_ECOG_last", "e_ECOG_max",
    "b_recent_or_ongoing", "b_recent_6m", "b_prog_1y", "b_adv", "b_adv_or_prog",
]
GATE_BASE = CLIN_BASE + [
    "v_PP_mean", "v_HRTRATE_mean", "v_BMI_mean", "v_wpct",
    "g_RRINTERV_mean", "q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE5_mean",
]
GATE_NO_QS = [c for c in GATE_BASE if not c.startswith("q_")]


def rank01(x):
    x = np.asarray(x, float)
    if len(x) <= 1:
        return np.full(len(x), 0.5, float)
    return (rankdata(x, method="average") - 0.5) / len(x)


def comparable(t, e):
    t = np.asarray(t, float)
    e = np.asarray(e, bool)
    ti = np.where(e)[0]
    diff = t[None, :] - t[ti, None]
    ii, jj = np.where((diff > 0) | ((diff == 0) & (~e[None, :])))
    return ti[ii], jj


def cindex_from_pairs(i, j, r):
    r = np.asarray(r, float)
    return float(((r[i] > r[j]) + 0.5 * (r[i] == r[j])).mean())


def _build_cache_index(subdir):
    idx = {}
    root = V46_CACHE_DIR / subdir
    if not root.is_dir():
        return idx
    for rp in root.glob("*.receipt.json"):
        d = json.loads(rp.read_text())
        csv_path = root / f"{d['key']}.csv"
        if csv_path.exists():
            idx[d["sha256"]] = csv_path
    return idx


def load_v46_cache_preds(row, target_ids, ref_idx, reg_idx):
    ref_path = ref_idx.get(row["reference_sha256"])
    reg_path = reg_idx.get(row["registry_sha256"])
    if ref_path is None or reg_path is None:
        return None
    ref_df = pd.read_csv(ref_path, dtype={"USUBJID": str}).set_index("USUBJID").reindex(target_ids)
    reg_df = pd.read_csv(reg_path, dtype={"USUBJID": str}).set_index("USUBJID").reindex(target_ids)
    if ref_df.isna().any().any() or reg_df.isna().any().any():
        return None
    out = pd.DataFrame(index=target_ids)
    out["v27_registry"] = ref_df["reference"].to_numpy(float)
    out["v18a_registry"] = reg_df["registry"].to_numpy(float)
    out["compact_ipcw_p"] = ref_df["Compact_IPCW_P"].to_numpy(float)
    out["v1_exact_c3"] = ref_df["V1_Exact_C3"].to_numpy(float)
    out["v20"] = rank01(0.46 * out["v18a_registry"].to_numpy() + 0.54 * out["compact_ipcw_p"].to_numpy())
    out["v46_primary"] = rank01(0.80 * out["v27_registry"].to_numpy() + 0.20 * out["v20"].to_numpy())
    return out


def fit_predict_all_heads(x_tr, y_tr, x_te, *, l2_beta=0.30, l2_delta=0.50, l2_gamma=0.30,
                          boost_seeds=(0, 1, 2, 3, 4), boost_rounds=120):
    """Fit all V63 standalone parametric, frailty, and latent-mixture heads strictly on train fold."""
    t_tr = y_tr["PROGRESSDAY"].to_numpy(float) - 99.0
    e_tr = y_tr["PROGRESS"].to_numpy(float)

    all_cols = CLIN_BASE + MEAS_CLIN
    noqs_cols = CLIN_BASE + MEAS_NO_QS

    sx = FitFoldScaler(all_cols, add_miss_flags=False).fit(x_tr)
    sg = FitFoldScaler(GATE_BASE, add_miss_flags=False).fit(x_tr)
    X_tr, X_te = sx.transform(x_tr), sx.transform(x_te)
    G_tr, G_te = sg.transform(x_tr), sg.transform(x_te)

    sxn = FitFoldScaler(noqs_cols, add_miss_flags=False).fit(x_tr)
    sgn = FitFoldScaler(GATE_NO_QS, add_miss_flags=False).fit(x_tr)
    Xn_tr, Xn_te = sxn.transform(x_tr), sxn.transform(x_te)
    Gn_tr, Gn_te = sgn.transform(x_tr), sgn.transform(x_te)

    preds = {}
    diag = {}

    # 1. Homogeneous K=1 AFT controls
    hom_list = []
    for fam, tag in [("weibull", "wb"), ("lognormal", "ln"), ("loglogistic", "ll")]:
        m = SingleAFT(fam, l2=l2_beta).fit(X_tr, t_tr, e_tr)
        preds[f"single_{tag}"] = rank01(m.predict(X_te, "cdf"))
        hom_list.append(preds[f"single_{tag}"])
    preds["single_ens"] = rank01(np.mean(hom_list, axis=0))

    # 2. Continuous Gamma-Frailty Weibull (Burr XII)
    mf = GammaFrailtyWeibull(l2=l2_beta, l2_theta=0.02).fit(X_tr, t_tr, e_tr)
    preds["frailty_wb"] = rank01(mf.predict(X_te, "cdf"))
    diag["frailty_theta"] = mf.theta_

    # 3. Linear 2-subgroup latent mixtures (shared, constant-pi, shrunk-slope)
    lm_const, lm_sh, lm_sk, lm_sk_rmst, lm_sk_med, lm_sk_gate, lm_noqs = [], [], [], [], [], [], []
    for fam, tag in [("weibull", "wb"), ("lognormal", "ln"), ("loglogistic", "ll")]:
        mc = LatentMixtureAFT(
            fam, l2_beta=l2_beta, l2_delta=l2_delta, l2_gamma=l2_gamma,
            delta_mode="shared", use_gate_cov=False, em_iters=12, init_quantiles=(0.35, 0.65),
        ).fit(X_tr, G_tr, t_tr, e_tr)
        lm_const.append(rank01(mc.predict(X_te, G_te, "cdf")))

        ms = LatentMixtureAFT(
            fam, l2_beta=l2_beta, l2_delta=l2_delta, l2_gamma=l2_gamma,
            delta_mode="shared", use_gate_cov=True, em_iters=12, init_quantiles=(0.35, 0.65),
        ).fit(X_tr, G_tr, t_tr, e_tr)
        preds[f"lm_{tag}_shared"] = rank01(ms.predict(X_te, G_te, "cdf"))
        lm_sh.append(preds[f"lm_{tag}_shared"])

        mh = LatentMixtureAFT(
            fam, l2_beta=l2_beta, l2_delta=l2_delta, l2_gamma=l2_gamma,
            delta_mode="shrink", use_gate_cov=True, em_iters=12, init_quantiles=(0.35, 0.65),
        ).fit(X_tr, G_tr, t_tr, e_tr)
        ch = mh.predict_components(X_te, G_te)
        preds[f"lm_{tag}_shrink"] = rank01(ch["cdf"])
        lm_sk.append(preds[f"lm_{tag}_shrink"])
        lm_sk_rmst.append(rank01(ch["rmst"]))
        lm_sk_med.append(rank01(ch["median"]))
        lm_sk_gate.append(rank01(ch["gate"]))
        diag[f"lm_{tag}_ll_gain"] = mh.raw_ll_gain_
        diag[f"lm_{tag}_gap"] = mh.gap_
        diag[f"lm_{tag}_pi"] = mh.mean_pi_fast_

        mn = LatentMixtureAFT(
            fam, l2_beta=l2_beta, l2_delta=l2_delta, l2_gamma=l2_gamma,
            delta_mode="shrink", use_gate_cov=True, em_iters=12, init_quantiles=(0.35, 0.65),
        ).fit(Xn_tr, Gn_tr, t_tr, e_tr)
        lm_noqs.append(rank01(mn.predict(Xn_te, Gn_te, "cdf")))

    preds["lin_mix_constpi"] = rank01(np.mean(lm_const, axis=0))
    preds["lin_mix_shared"] = rank01(np.mean(lm_sh, axis=0))
    preds["lin_mix_shrink"] = rank01(np.mean(lm_sk, axis=0))
    preds["lin_mix_rmst"] = rank01(np.mean(lm_sk_rmst, axis=0))
    preds["lin_mix_med"] = rank01(np.mean(lm_sk_med, axis=0))
    preds["lin_mix_gate"] = rank01(np.mean(lm_sk_gate, axis=0))
    lin_noqs = rank01(np.mean(lm_noqs, axis=0))

    # 4. Exact 2nd-order Newton EM-boosted latent-subgroup mixture vs K=1 boosted control
    bs_preds, bm_preds, bm_rmst, bm_gate, bm_noqs, bm_lls = [], [], [], [], [], []
    for fam in ("weibull", "lognormal", "loglogistic"):
        for sd in boost_seeds:
            bs = NewtonBoostedMixture(
                fam, is_mixture=False, n_rounds=boost_rounds, lr=0.04, max_depth=2,
                min_leaf=22, subsample=0.75, colsample=0.55, l2_leaf=18.0, seed=sd * 101 + 7,
            )
            bs_preds.append(rank01(bs.fit_predict_components(X_tr, t_tr, e_tr, X_te)["cdf"]))

            bm = NewtonBoostedMixture(
                fam, is_mixture=True, n_rounds=boost_rounds, lr=0.04, max_depth=2,
                min_leaf=22, subsample=0.75, colsample=0.55, l2_leaf=18.0,
                l2_gate_leaf=3.0, delta_scale=0.25, gate_scale=0.75, seed=sd * 101 + 7,
            )
            cb = bm.fit_predict_components(X_tr, t_tr, e_tr, X_te)
            bm_preds.append(rank01(cb["cdf"]))
            bm_rmst.append(rank01(cb["rmst"]))
            bm_gate.append(rank01(cb["gate"]))
            bm_lls.append(bm.raw_ll_gain_)

            bn = NewtonBoostedMixture(
                fam, is_mixture=True, n_rounds=boost_rounds, lr=0.04, max_depth=2,
                min_leaf=22, subsample=0.75, colsample=0.55, l2_leaf=18.0,
                l2_gate_leaf=3.0, delta_scale=0.25, gate_scale=0.75, seed=sd * 101 + 7,
            )
            bm_noqs.append(rank01(bn.fit_predict_components(Xn_tr, t_tr, e_tr, Xn_te)["cdf"]))

    preds["boost_single"] = rank01(np.mean(bs_preds, axis=0))
    preds["boost_mix"] = rank01(np.mean(bm_preds, axis=0))
    preds["boost_mix_rmst"] = rank01(np.mean(bm_rmst, axis=0))
    preds["boost_mix_gate"] = rank01(np.mean(bm_gate, axis=0))
    boost_noqs_ens = rank01(np.mean(bm_noqs, axis=0))
    diag["boost_mix_ll_gain"] = float(np.mean(bm_lls))

    # 5. Primary standalone V63 latent-subgroup mixture ensemble (pure mixture likelihoods, fixed 50/50)
    preds["v63_primary"] = rank01(0.5 * preds["lin_mix_shrink"] + 0.5 * preds["boost_mix"])
    preds["v63_rmst"] = rank01(0.5 * preds["lin_mix_rmst"] + 0.5 * preds["boost_mix_rmst"])
    preds["v63_noqs"] = rank01(0.5 * lin_noqs + 0.5 * boost_noqs_ens)
    # Matched homogeneous K=1 hybrid control (isolates latent mixture gain cleanly!)
    preds["single_hybrid_ctrl"] = rank01(0.5 * preds["single_ens"] + 0.5 * preds["boost_single"])

    return pd.DataFrame(preds, index=x_te.index), diag


def paired_bootstrap_ci(rows_data, col_a, col_b, draws=2000, seed=63001):
    """Conditional paired patient bootstrap matching V46/V54/V61."""
    rng = np.random.default_rng(seed)
    all_ids = sorted({pid for d in rows_data for pid in d["ids"]})
    id_to_idx = {pid: k for k, pid in enumerate(all_ids)}
    n_tot = len(all_ids)
    pre = []
    for d in rows_data:
        pidx = np.array([id_to_idx[pid] for pid in d["ids"]], dtype=int)
        i, j = d["i"], d["j"]
        a = d["df"][col_a].to_numpy(float)
        b = d["df"][col_b].to_numpy(float)
        ca = ((a[i] > a[j]) + 0.5 * (a[i] == a[j])).astype(float)
        cb = ((b[i] > b[j]) + 0.5 * (b[i] == b[j])).astype(float)
        pre.append((pidx[i], pidx[j], ca - cb))

    point = float(np.mean([x[2].mean() for x in pre]))
    vals = np.empty(draws, float)
    for b_idx in range(draws):
        w = rng.multinomial(n_tot, np.full(n_tot, 1.0 / n_tot)).astype(float)
        fold_diffs = []
        for pi, pj, diff in pre:
            pw = w[pi] * w[pj]
            s = pw.sum()
            if s > 0:
                fold_diffs.append(float((pw * diff).sum() / s))
        vals[b_idx] = float(np.mean(fold_diffs))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, float(lo), float(hi)


_WORKER_STATE = {}


def _init_worker(meta, feat, boost_seeds):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_STATE["meta"] = meta
    _WORKER_STATE["feat"] = feat
    _WORKER_STATE["boost_seeds"] = boost_seeds


def _run_job(job):
    tf = perf_counter()
    meta = _WORKER_STATE["meta"]
    feat = _WORKER_STATE["feat"]
    boost_seeds = _WORKER_STATE["boost_seeds"]
    ids_tr, ids_te = job["ids_tr"], job["ids_te"]
    preds, diag = fit_predict_all_heads(
        feat.loc[ids_tr], meta.loc[ids_tr, LABELS], feat.loc[ids_te],
        boost_seeds=boost_seeds,
    )
    return job["key"], preds, diag, perf_counter() - tf


def run(mode="full", root="data/raw", dest=None, draws=2000, boost_seeds=(0, 1, 2), workers=4):
    t0 = perf_counter()
    dest = Path("artifacts/v63") / mode if dest is None else Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    meta, feat, flags = load_panel(root, "train")
    ref_idx = _build_cache_index("reference")
    reg_idx = _build_cache_index("registry")
    print(f"Loaded panel n={len(meta)} ({int(meta['PROGRESS'].sum())} events); "
          f"V46 cache indexed: ref={len(ref_idx)}, reg={len(reg_idx)}; "
          f"workers={workers}, boost_seeds={list(boost_seeds)} ({perf_counter()-t0:.1f}s)",
          flush=True)

    v46_folds_ref = pd.read_csv(V46_FULL_DIR / "folds.csv") if (V46_FULL_DIR / "folds.csv").exists() else None
    v46_dom_ref = pd.read_csv(V46_FULL_DIR / "domain_holdouts.csv") if (V46_FULL_DIR / "domain_holdouts.csv").exists() else None
    v61_folds_ref = pd.read_csv(V61_FULL_DIR / "folds.csv") if (V61_FULL_DIR / "folds.csv").exists() else None
    v61_dom_ref = pd.read_csv(V61_FULL_DIR / "domain_holdouts.csv") if (V61_FULL_DIR / "domain_holdouts.csv").exists() else None
    v61_oof_ref = pd.read_csv(V61_FULL_DIR / "oof.csv", dtype={"USUBJID": str}) if (V61_FULL_DIR / "oof.csv").exists() else None

    active_grids = {"v46": {"registry_a": [8101]}} if mode == "smoke" else GRIDS
    run_domains = mode == "full"

    # Build deterministic job list
    jobs = []
    for version, grid in active_grids.items():
        for split, seeds in grid.items():
            for seed in seeds:
                cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                for k, (tr_i, te_i) in enumerate(cv.split(meta, meta["PROGRESS"]), 1):
                    jobs.append(dict(
                        kind="fold",
                        key=("fold", version, split, seed, k),
                        ids_tr=meta.index[tr_i],
                        ids_te=meta.index[te_i],
                    ))
    if run_domains:
        for axis in flags.columns:
            for val in (0, 1):
                dom_name = f"{axis}={val}"
                mask = flags[axis].eq(val)
                jobs.append(dict(
                    kind="domain",
                    key=("domain", dom_name),
                    ids_tr=meta.index[~mask],
                    ids_te=meta.index[mask],
                ))

    results = {}
    if workers <= 1 or len(jobs) <= 1:
        _init_worker(meta, feat, boost_seeds)
        for idx, job in enumerate(jobs, 1):
            key, preds, diag, dt = _run_job(job)
            results[key] = (preds, diag)
            print(f"  [{idx:2d}/{len(jobs)} {perf_counter()-t0:5.1f}s] {key} ({dt:.1f}s)", flush=True)
    else:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=(meta, feat, boost_seeds)) as ex:
            futs = [ex.submit(_run_job, job) for job in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                key, preds, diag, dt = fut.result()
                results[key] = (preds, diag)
                print(f"  [{idx:2d}/{len(jobs)} {perf_counter()-t0:5.1f}s] {key} ({dt:.1f}s)", flush=True)

    fold_rows, diag_rows, oof_frames = [], [], []
    comp_v46 = {s: [] for s in ("registry_a", "registry_b")}
    comp_v61 = {s: [] for s in ("fresh_a", "fresh_b")}

    for version, grid in active_grids.items():
        for split, seeds in grid.items():
            for seed in seeds:
                cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                for k, (tr_i, te_i) in enumerate(cv.split(meta, meta["PROGRESS"]), 1):
                    ids_tr, ids_te = meta.index[tr_i], meta.index[te_i]
                    preds, diag = results[("fold", version, split, seed, k)]
                    held = meta.loc[ids_te]
                    i_idx, j_idx = comparable(held["PROGRESSDAY"].to_numpy() - 99.0,
                                              held["PROGRESS"].to_numpy())
                    row = dict(grid=version, split=split, seed=seed, fold=k,
                               fit_n=len(ids_tr), target_n=len(ids_te), pairs=len(i_idx))
                    for col in preds.columns:
                        row[col] = cindex_from_pairs(i_idx, j_idx, preds[col].to_numpy())

                    if version == "v46" and v46_folds_ref is not None:
                        m = v46_folds_ref[(v46_folds_ref["split"] == split)
                                          & (v46_folds_ref["seed"] == seed)
                                          & (v46_folds_ref["fold"] == k)]
                        if len(m) == 1:
                            mr = m.iloc[0]
                            assert int(mr["pairs"]) == len(i_idx)
                            for rc in ("v27_registry", "registry", "compact", "v20", "v45_primary"):
                                row[f"ref_{rc}"] = float(mr[rc])
                            bpreds = load_v46_cache_preds(mr, ids_te, ref_idx, reg_idx)
                            if bpreds is not None:
                                joined = pd.concat([preds, bpreds], axis=1)
                                row["corr_v20"] = float(spearmanr(joined["v63_primary"], joined["v20"]).statistic)
                                row["corr_v46"] = float(spearmanr(joined["v63_primary"], joined["v46_primary"]).statistic)
                                row["corr_v27"] = float(spearmanr(joined["v63_primary"], joined["v27_registry"]).statistic)
                                for w in (10, 15, 20, 30, 50):
                                    fw = w / 100.0
                                    for name, base_c in [("v20", "v20"), ("v46", "v46_primary"), ("v27", "v27_registry")]:
                                        bcol = f"blend_{name}_{w}"
                                        joined[bcol] = rank01(
                                            (1 - fw) * joined[base_c].to_numpy()
                                            + fw * joined["v63_primary"].to_numpy()
                                        )
                                        row[bcol] = cindex_from_pairs(i_idx, j_idx, joined[bcol].to_numpy())
                                comp_v46[split].append(dict(ids=list(ids_te), i=i_idx, j=j_idx, df=joined))

                    if version == "v61" and v61_folds_ref is not None:
                        m = v61_folds_ref[(v61_folds_ref["split"] == split)
                                          & (v61_folds_ref["seed"] == seed)
                                          & (v61_folds_ref["fold"] == k)]
                        if len(m) == 1:
                            mr = m.iloc[0]
                            assert int(mr["pairs"]) == len(i_idx)
                            for rc in ("v54_primary", "v55_marginal", "v59_fixed", "v61_temporal_bounded"):
                                row[f"ref_{rc}"] = float(mr[rc])
                            if v61_oof_ref is not None:
                                om = v61_oof_ref[(v61_oof_ref["split"] == split)
                                                 & (v61_oof_ref["seed"] == seed)
                                                 & (v61_oof_ref["fold"] == k)].set_index("USUBJID").reindex(ids_te)
                                if not om["v59_fixed"].isna().any():
                                    j61 = pd.DataFrame({
                                        "v63_primary": preds["v63_primary"].to_numpy(float),
                                        "v59_fixed": om["v59_fixed"].to_numpy(float),
                                        "single_hybrid_ctrl": preds["single_hybrid_ctrl"].to_numpy(float),
                                    }, index=ids_te)
                                    row["corr_v59"] = float(spearmanr(j61["v63_primary"], j61["v59_fixed"]).statistic)
                                    j61["blend_v59_50"] = rank01(0.5 * j61["v59_fixed"] + 0.5 * j61["v63_primary"])
                                    row["blend_v59_50"] = cindex_from_pairs(i_idx, j_idx, j61["blend_v59_50"].to_numpy())
                                    comp_v61[split].append(dict(ids=list(ids_te), i=i_idx, j=j_idx, df=j61))

                    fold_rows.append(row)
                    diag_rows.append(dict(grid=version, split=split, seed=seed, fold=k, **diag))
                    oof_p = preds.copy()
                    oof_p.insert(0, "fold", k)
                    oof_p.insert(0, "seed", seed)
                    oof_p.insert(0, "split", split)
                    oof_p.insert(0, "grid", version)
                    oof_frames.append(oof_p.reset_index())

                sub = [r for r in fold_rows if r["split"] == split and r["seed"] == seed]
                print(
                    f"==> {split} {seed}: ctrl={np.mean([r['single_hybrid_ctrl'] for r in sub]):.5f}  "
                    f"lin_mix={np.mean([r['lin_mix_shrink'] for r in sub]):.5f}  "
                    f"boost_mix={np.mean([r['boost_mix'] for r in sub]):.5f}  "
                    f"v63={np.mean([r['v63_primary'] for r in sub]):.5f}  "
                    f"noqs={np.mean([r['v63_noqs'] for r in sub]):.5f}"
                    + (f"  | ref_v20={np.mean([r['ref_v20'] for r in sub]):.5f}  "
                       f"v46={np.mean([r['ref_v45_primary'] for r in sub]):.5f}  "
                       f"v46+20={np.mean([r['blend_v46_20'] for r in sub]):.5f}"
                       if "blend_v46_20" in sub[0] else
                       f"  | ref_v59={np.mean([r['ref_v59_fixed'] for r in sub]):.5f}"),
                    flush=True,
                )

    dom_rows = []
    if run_domains:
        for axis in flags.columns:
            for val in (0, 1):
                dom_name = f"{axis}={val}"
                mask = flags[axis].eq(val)
                ids_tr, ids_te = meta.index[~mask], meta.index[mask]
                preds, _ = results[("domain", dom_name)]
                held = meta.loc[ids_te]
                i_idx, j_idx = comparable(held["PROGRESSDAY"].to_numpy() - 99.0,
                                          held["PROGRESS"].to_numpy())
                row = dict(domain=dom_name, fit_n=len(ids_tr), target_n=len(ids_te), pairs=len(i_idx))
                for col in preds.columns:
                    row[col] = cindex_from_pairs(i_idx, j_idx, preds[col].to_numpy())
                if v46_dom_ref is not None:
                    m = v46_dom_ref[v46_dom_ref["domain"] == dom_name]
                    if len(m) == 1:
                        mr = m.iloc[0]
                        for rc in ("v27_registry", "registry", "compact", "v20", "v45_primary"):
                            row[f"ref_{rc}"] = float(mr[rc])
                        bpreds = load_v46_cache_preds(mr, ids_te, ref_idx, reg_idx)
                        if bpreds is not None:
                            for w in (10, 15, 20, 30):
                                fw = w / 100.0
                                for name, bc in [("v20", "v20"), ("v46", "v46_primary"), ("v27", "v27_registry")]:
                                    row[f"blend_{name}_{w}"] = cindex_from_pairs(
                                        i_idx, j_idx,
                                        rank01((1 - fw) * bpreds[bc].to_numpy() + fw * preds["v63_primary"].to_numpy()),
                                    )
                if v61_dom_ref is not None:
                    m = v61_dom_ref[v61_dom_ref["domain"] == dom_name]
                    if len(m) == 1:
                        row["ref_v59_fixed"] = float(m.iloc[0]["v59_fixed"])
                dom_rows.append(row)
                print(f"==> domain {dom_name}: ctrl={row['single_hybrid_ctrl']:.5f}  "
                      f"v63={row['v63_primary']:.5f}  v63_noqs={row['v63_noqs']:.5f}"
                      + (f"  | v20={row['ref_v20']:.5f}  v46={row['ref_v45_primary']:.5f}  "
                         f"v46+20={row.get('blend_v46_20', np.nan):.5f}"
                         if "ref_v20" in row else ""), flush=True)

    folds_df = pd.DataFrame(fold_rows)
    diag_df = pd.DataFrame(diag_rows)
    dom_df = pd.DataFrame(dom_rows)
    oof_df = pd.concat(oof_frames, ignore_index=True)

    folds_df.to_csv(dest / "folds.csv", index=False)
    diag_df.to_csv(dest / "diagnostics.csv", index=False)
    oof_df.to_csv(dest / "oof.csv", index=False)
    if not dom_df.empty:
        dom_df.to_csv(dest / "domain_holdouts.csv", index=False)

    num_cols = [c for c in folds_df.columns if c not in ("grid", "split", "seed", "fold", "fit_n", "target_n", "pairs")]
    folds_df.groupby("split", sort=False)[num_cols].mean().reset_index().to_csv(dest / "summary.csv", index=False)

    paired_rows = []
    if mode == "full":
        for sp in ("registry_a", "registry_b"):
            if comp_v46[sp]:
                for ca, cb in [
                    ("v63_primary", "single_hybrid_ctrl"),
                    ("lin_mix_shrink", "single_ens"),
                    ("lin_mix_shrink", "lin_mix_constpi"),
                    ("boost_mix", "boost_single"),
                    ("frailty_wb", "single_wb"),
                    ("blend_v20_10", "v20"),
                    ("blend_v20_20", "v20"),
                    ("blend_v46_15", "v46_primary"),
                    ("blend_v46_20", "v46_primary"),
                    ("blend_v46_30", "v46_primary"),
                    ("blend_v27_20", "v27_registry"),
                    ("blend_v27_30", "v27_registry"),
                ]:
                    pt, lo, hi = paired_bootstrap_ci(comp_v46[sp], ca, cb, draws=draws)
                    wins = sum(
                        cindex_from_pairs(d["i"], d["j"], d["df"][ca].to_numpy())
                        > cindex_from_pairs(d["i"], d["j"], d["df"][cb].to_numpy())
                        for d in comp_v46[sp]
                    )
                    paired_rows.append(dict(split=sp, cand=ca, ref=cb, gain=pt, ci_lo=lo, ci_hi=hi,
                                            wins=wins, total=len(comp_v46[sp])))
        for sp in ("fresh_a", "fresh_b"):
            if comp_v61[sp]:
                for ca, cb in [("v63_primary", "v59_fixed"), ("v63_primary", "single_hybrid_ctrl")]:
                    pt, lo, hi = paired_bootstrap_ci(comp_v61[sp], ca, cb, draws=draws)
                    wins = sum(
                        cindex_from_pairs(d["i"], d["j"], d["df"][ca].to_numpy())
                        > cindex_from_pairs(d["i"], d["j"], d["df"][cb].to_numpy())
                        for d in comp_v61[sp]
                    )
                    paired_rows.append(dict(split=sp, cand=ca, ref=cb, gain=pt, ci_lo=lo, ci_hi=hi,
                                            wins=wins, total=len(comp_v61[sp])))

    if paired_rows:
        pd.DataFrame(paired_rows).to_csv(dest / "paired.csv", index=False)

    choice = {
        "protocol": "v63_latent_subgroup_mixture_v2",
        "mode": mode,
        "boost_seeds": list(boost_seeds),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "folds": int(len(folds_df)),
        "domains": int(len(dom_df)),
    }
    (dest / "choice.json").write_text(json.dumps(choice, indent=2))
    print(f"\nDone in {perf_counter()-t0:.1f}s -> {dest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="full", choices=["smoke", "full"])
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--dest", default=None)
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    run(mode=args.mode, root=args.root, dest=args.dest, draws=args.draws)


if __name__ == "__main__":
    main()

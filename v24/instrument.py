"""Reviewed V13 source hooks: capture outputs, never alter the Kaggle recipe."""
import ast
import hashlib

from .runtime import WEIGHTS,FIELDS

REFERENCE_SHA="55f7080552a5456a5caa34f98965b12a639111120afe7265b9de464b0c41e5e1"
CAPTURE="v24_trial_terms.csv"
DAY_LINE="        d1 = rank01(0.65 * d1_base + 0.35 * spfn_t1) if spfn_t1 is not None else rank01(d1_base)"
BASE_LINE="        d1_base = 0.65 * w1 + 0.35 * tc1"
PRED_LINE="        pred[idx1] = rank01(sum(w * rank01(t1s[k]) for k, w in W_T1.items()))"
TRIAL_PFN_LINE="        spfn_t1 = rank01(pw.trial_pfn_ranks(spfn_est, spfn_x_te.iloc[idx1]))"
MARKER="    pred_map = pd.Series(pred, index=test[ID].values)"
ROOT_LINE="\nROOT = find_data_root()\n"
HAZARD_CHECK='    assert c_dh > 0.635, f"C3_DiscreteHaz check failed: {c_dh}"'
REGISTRY_HEAD="    ch = oh.our_heads(train, tr_tabs, test, te_tabs, T, E)"
PFN_IF="    if IS_KAGGLE and n_te1 > 0:"


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def replace_one(s,old,new):
    if s.count(old)!=1:
        raise ValueError("Unexpected V13 hook layout: "+old[:160])
    return s.replace(old,new,1)


def checked_source(source):
    if digest(source)!=REFERENCE_SHA:
        raise ValueError("Unreviewed reference: expected pinned V13 version 1")
    for line in (DAY_LINE,BASE_LINE,PRED_LINE,TRIAL_PFN_LINE,MARKER):
        if source.splitlines().count(line)!=1:
            raise ValueError("Reviewed V13 scoring boundary changed: "+line)
    weights=[ast.literal_eval(n.value) for n in ast.walk(ast.parse(source))
             if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="W_T1"]
    if len(weights)!=1 or list(weights[0].items())!=list(WEIGHTS.items()):
        raise ValueError("Unexpected trial weights/order")
    return source


def capture_source(source):
    checked_source(source)
    # The hook is after both study predictions are already calculated.
    # Only read existing local variables, never mutate components or pred.
    hook=f"""    if n_te1 > 0:
        if spfn_t1 is None:
            raise ValueError("V24 requires original SurvivalPFN output")
        pd.DataFrame({{ID: test[ID].values[idx1], **t1s,
                      "d1_base": d1_base, "spfn_t1": spfn_t1,
                      "reference": pred[idx1]}}).to_csv({CAPTURE!r}, index=False)
    else:
        pd.DataFrame(columns=[ID, *{list(FIELDS)!r}]).to_csv({CAPTURE!r}, index=False)
"""
    out=replace_one(source,MARKER,hook+MARKER)
    compile(out,"v24_capture.py","exec")
    return out


def fold_source(source):
    out=capture_source(source)
    out=replace_one(out,ROOT_LINE,"\nROOT = Path.cwd()\n")
    out=replace_one(out,PFN_IF,"    if n_te1 > 0:")
    diagnostic="""    if not np.isfinite(c_dh) or not 0 <= c_dh <= 1:
        raise ValueError(f"Invalid C3_DiscreteHaz C-index {c_dh}")
    if c_dh <= 0.635:
        print(f"V24 proxy fold only: C3_DiscreteHaz {c_dh} below full-data threshold", flush=True)"""
    out=replace_one(out,HAZARD_CHECK,diagnostic)
    # All held-out rows are trial-routed; this avoids the registry-only static
    # compact-column bug observed in V19 when rare training-fold features drop.
    out=replace_one(out,REGISTRY_HEAD,REGISTRY_HEAD+" if n_te2 > 0 else {}")
    return out


def screening_source(source):
    """Approximate screen: use matched registry OOF shared terms, not a promotion fit."""
    out=fold_source(source)
    start="    # 4. Exact Proven V1 Probit Ensemble (10x5 = 50-fold ultra-low-variance + Full-Refit!)"
    end="    # 6. Harrell-C Aligned Wide_Clin_Super (ST=1) & Exact Compact IPCW+Pair (ST=2)"
    if out.count(start)!=1 or out.count(end)!=1:
        raise ValueError("Unexpected expensive-section boundaries")
    a,b=out.index(start),out.index(end)
    if a>=b:
        raise ValueError("Invalid section order")
    slice_=out[a:b]
    if "v1.main()" not in slice_ or "run_c3_discrete_haz(" not in slice_:
        raise ValueError("Expected both original model fits")
    insert="""    # V24 approximate screen: matched held-out registry ranks.
    if n_te2 or n_te1 != len(test):
        raise ValueError("Screen requires all-trial proxy queries")
    _shared = pd.read_csv(Path.cwd() / "v24_shared.csv", dtype={ID:str},
                         converters={"V1_Exact_C3":float,"C3_DiscreteHaz":float}).set_index(ID)
    if not _shared.index.is_unique or set(_shared.index)!=set(test[ID].astype(str)):
        raise ValueError("Screen shared patient mismatch")
    _shared = _shared.loc[test[ID].astype(str)]
    v1_aligned = _shared["V1_Exact_C3"].to_numpy(float)
    dh_t1 = _shared["C3_DiscreteHaz"].to_numpy(float)
    dh_t2 = np.zeros(0)
    if not np.isfinite(_shared.to_numpy()).all():
        raise ValueError("Nonfinite shared ranks")
    print("[4-5/6] V24 SCREEN ONLY: reused V19 registry Probit & hazard ranks", flush=True)

"""
    out=out[:a]+insert+out[b:]
    compile(out,"v24_screen.py","exec")
    return out

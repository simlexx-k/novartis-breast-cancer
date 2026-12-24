"""Patient-level history, disease burden and changes through day 99 for Probit."""
import numpy as np
import pandas as pd

from features import ID, read_table
from probit import predict_families, probit_ranks, probit_submission
from probit_tuning import fit_kernel_arrays

BLOCKS = ("history", "burden", "changes")
FEATURE_VARIANTS = (*BLOCKS, "combined")


def history_features(med, radio, surgery, index):
    """Use recorded intervals only. Merge overlapping courses before summing time."""
    out = pd.DataFrame(index=index)
    start, end = med.PTMEDSTARTDAY, med.PTMEDENDDAY
    if (start.gt(99).any() or end.gt(99).any() or radio.RADIOENDDAY.gt(99).any()
            or surgery.SURGERYDAY.gt(99).any()):
        raise ValueError("History after day 99")
    valid = start.le(end)
    # Two years ending at day 0. Intervals are half-open and can have fractional days.
    a, b = start.clip(-730, 0), end.clip(-730, 0)
    courses = med.assign(a=a, b=b).loc[valid & a.lt(b)].sort_values([ID, "a", "b"])
    furthest = courses.groupby(ID).b.cummax()
    prior_end = furthest.groupby(courses[ID]).shift()
    covered = courses.b - np.fmax(courses.a, prior_end)
    out["history_days"] = covered.clip(lower=0).groupby(courses[ID]).sum()
    out["history_gaps"] = (courses.a - prior_end).gt(30).groupby(courses[ID]).sum()
    out["history_classes"] = courses.groupby(ID).PTMEDNAM.nunique()
    signal = med.PTMEDREAS.eq(1) | med.PTMEDBRESP.eq(4)
    by = med[ID]
    recent = 365 / (365 + 99 - end)
    for code in (2, 5):
        out[f"history_signal_{code}"] = recent.where(signal & med.PTMEDNAM.eq(code)).groupby(by).max()
    out["history_radio_3"] = (365 / (365 + 99 - radio.RADIOENDDAY)).where(
        radio.RADIOSET.eq(3)).groupby(radio[ID]).max()
    out["history_surgery_residual"] = (730 / (730 + 99 - surgery.SURGERYDAY)).where(
        surgery.SURGERYRESIDIS.eq(1)).groupby(surgery[ID]).max()
    return out.fillna(0.)


def burden_features(x):
    """Cross baseline sites with grade, receptor status and recorded history."""
    sites = x.p_nmeta
    return pd.DataFrame({
        "burden_grade": sites * x.p_high_grade,
        "burden_receptor": sites * x.p_pr_neg,
        "burden_recurrent": sites * x.p_recurrent,
        "burden_recent_dx": sites * x.p_recency_rec_dx_1095,
        "burden_prior": sites * x.m_recency_end_365,
        "burden_progression": sites * x.m_reas_prog.clip(upper=1),
        "burden_visceral_grade": x.p_visceral_cnt * x.p_high_grade,
        "burden_visceral_receptor": x.p_visceral_cnt * x.p_pr_neg,
    }, index=x.index)


def change_features(vs, ecog, x):
    """Contrast median daily values in two windows without using visit counts."""
    def windows(table, day, cols):
        if table[day].gt(99).any():
            raise ValueError("Observation after day 99")
        daily = table.groupby([ID, day])[cols].median().reset_index()
        def summarize(mask):
            return daily.loc[mask].groupby(ID)[cols].median().reindex(x.index)
        return summarize(daily[day].le(14)), summarize(daily[day].ge(56))

    vs = vs.assign(ratio=vs.HRTRATE / vs.SYSBP.where(vs.SYSBP > 0))
    early, late = windows(vs, "VSTESTDAY", ["WEIGHT", "SYSBP", "HRTRATE", "ratio"])
    before, after = windows(ecog, "ECOGDAY", ["ECOG"])
    loss = (1 - late.WEIGHT / early.WEIGHT.where(early.WEIGHT > 0)).clip(lower=0)
    pulse = late.HRTRATE - early.HRTRATE
    return pd.DataFrame({
        "changes_hr": pulse,
        "changes_bp": late.SYSBP - early.SYSBP,
        "changes_ratio": late.ratio - early.ratio,
        "changes_loss": loss,
        "changes_loss_sites": loss * x.p_nmeta,
        "changes_loss_ecog": loss * after.ECOG,
        "changes_ecog_sites": (after.ECOG - before.ECOG) * x.p_nmeta,
        "changes_pulse_loss": pulse.clip(lower=0) * loss,
    }, index=x.index)


def extra_features(root, split, x):
    def table(name):
        return read_table(root / split / f"{name}.csv")
    return pd.concat([history_features(table("PriorMED"), table("PriorRAD"), table("PriorSUR"), x.index),
                      burden_features(x), change_features(table("VS"), table("ECOG"), x)], axis=1)


def feature_kernels(m, train, patients, query, variants, *, subsets=None):
    """Share column-wise preprocessing across feature sets within one training fold."""
    if (not train.index.equals(patients.index) or not train.index.is_unique
            or not train.index.intersection(query.index).empty):
        raise ValueError("Misaligned or overlapping feature patients")
    base = m.select_usable_c3(train)
    extras = [col for col in train if col.startswith(tuple(k + "_" for k in BLOCKS))
              and train[col].nunique() > 1 and train[col].notna().sum() >= 30]
    cols = base + extras
    state = m.prep_fit(train[cols])
    x = m.prep_apply(state, train[cols])
    z = m.prep_apply(state, query.reindex(columns=cols))
    for name in variants:
        if subsets is not None:
            requested = subsets[name]
            if not set(requested).issubset(cols[len(base):]):
                raise ValueError("Missing or unsupported interaction in subset")
            keep = [i for i, c in enumerate(cols) if i < len(base) or c in requested]
        elif name in (*FEATURE_VARIANTS, "control"):
            keep = [i for i, c in enumerate(cols) if i < len(base) or name == "combined"
                    or c.startswith(name + "_")]
        else:
            raise ValueError("Unknown Probit feature group")
        yield name, fit_kernel_arrays(x[:, keep], patients, z[:, keep], query.index, [.015])[.015]


def feature_submission(root, module, variant, output, *, interactions=None):
    if variant not in (*FEATURE_VARIANTS, "subset"):
        raise ValueError("Expected a clinical feature variant")
    if variant == "subset" and not interactions:
        raise ValueError("Missing selected disease-site interactions")

    def predict(m, train, patients, query, study):
        if not study.index.equals(query.index):
            raise ValueError("Misaligned study labels")
        if variant == "subset":
            x = train.join(burden_features(train))
            z = query.join(burden_features(query))
            subsets = {variant: interactions}
        else:
            x = train.join(extra_features(root, "train", train))
            z = query.join(extra_features(root, "test", query))
            subsets = None
        _, kernels = next(feature_kernels(m, x, patients, z, [variant], subsets=subsets))
        raw = predict_families(m, train, patients, query, kernels=kernels)
        return pd.concat([probit_ranks(m, group) for _, group in raw.groupby(study)])

    probit_submission(root, module, output, predictor=predict)


if __name__ == "__main__":
    import argparse
    from peak_reference import load_probit
    from trio_experiment import OUT, ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=(*FEATURE_VARIANTS, "subset"))
    args = parser.parse_args()
    module = load_probit()
    module.torch.set_num_threads(2)
    if args.variant == "subset":
        from probit_ablation import selected_features
        feature_submission(ROOT, module, args.variant, OUT / "probit_subset_submission.csv",
                           interactions=selected_features())
    else:
        feature_submission(ROOT, module, args.variant, OUT / "probit_features_submission.csv")

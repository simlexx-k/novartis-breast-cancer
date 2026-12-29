"""Patient-local V66 inputs. Each encoder field belongs to one maskable block."""
from pathlib import Path

import numpy as np
import pandas as pd

from v63.panel import ID, LANDMARK, CORE_CLIN, MEAS_NO_QS, load_panel, _read_csv

BLOCKS = ("disease", "history", "early", "later")
AUX_PREFIX = ("CMATC_", "MHHLG_", "SAEHLG_", "CTCHLG_")


def windows(root, split, ids):
    tables = (
        ("VS", "VSTESTDAY", ["SYSBP", "DIABP", "HRTRATE", "WEIGHT"]),
        ("ECOG", "ECOGDAY", ["ECOG"]),
        ("ECG", "ECGDAY", ["QTCFTIME", "RRINTERV", "EGHEARTRAT"]),
    )
    frames = []
    for table, day, cols in tables:
        df = _read_csv(root/split/f"{table}.csv", required=[day, *cols])
        df = df[df[day].between(-45, LANDMARK)].copy()
        for col in cols:
            v = df[col]
            df[col] = v.where(v.between(0, 4) if col == "ECOG" else v > 0)
        daily = df.groupby([ID,day])[cols].median().reset_index()
        if table == "VS":
            daily["pulse"] = daily.SYSBP-daily.DIABP
            daily["shock"] = daily.HRTRATE/daily.SYSBP
            cols = [*cols,"pulse","shock"]
        for name, lo, hi in (("early",-45,28), ("later",29,99)):
            values = daily[daily[day].between(lo,hi)].groupby(ID)[cols].mean()
            frames.append(values.reindex(ids).add_prefix(name+"__"))
    return pd.concat(frames, axis=1)


def histories(root, split, ids):
    fields = {}
    for table, start, end in (("PriorMED","PTMEDSTARTDAY","PTMEDENDDAY"),
                              ("PriorRAD","RADIOSTARTDAY","RADIOENDDAY"),
                              ("PriorSUR","SURGERYDAY",None)):
        cols = [start] if end is None else [start,end]
        raw = _read_csv(root/split/f"{table}.csv", required=cols)
        group = raw.groupby(ID)[start]
        first, last = group.min().reindex(ids), group.max().reindex(ids)
        fields[table+"_span"] = np.log1p((last-first).clip(lower=0)).fillna(0)
        fields[table+"_last"] = -np.log1p((99-last).clip(lower=0))
        fields[table+"_recent"] = np.exp((last-99)/730).fillna(0)
        if end:
            days = (raw[end]-raw[start]).clip(lower=0)
            fields[table+"_total"] = np.log1p(days.groupby(raw[ID]).sum().reindex(ids,fill_value=0))
    return pd.DataFrame(fields,index=ids)


def panel(root="data/raw", split="train"):
    root = Path(root)
    meta, v, flags = load_panel(root,split)
    ids = meta.index
    disease = v[[c for c in CORE_CLIN if c.startswith("p_")]].copy()
    disease["stage"] = meta.STAGEINIT.where(meta.STAGEINIT.between(1,8))
    disease["grade_high"] = v.p_grade.ge(3).where(v.p_grade.notna()).astype(float)
    history = v[[c for c in CORE_CLIN if c.startswith(("b_","m_","r_","s_","x_"))]].copy()
    disease["x_dx_recur_r1"] = history.pop("x_dx_recur_r1")
    history = history.join(histories(root,split,ids))
    visits = windows(root,split,ids)
    encoder = pd.concat([disease.add_prefix("disease__"), history.add_prefix("history__"), visits],axis=1)

    # Derived and full-window records are kept out of the reconstruction inputs.
    raw = v[[*CORE_CLIN, *MEAS_NO_QS, "v_pulse_sbp", "g_hr_combo", "v_weight_loss",
             "i_nmeta_prog","i_nmeta_ecog","i_rec2_ther1","i_denovo_nmeta"]].copy()
    raw = raw.join(history.drop(columns=raw.columns,errors="ignore"))
    raw["shock"] = v.g_hr_combo/v.v_SYSBP_mean
    raw["dx_stage"] = disease.stage
    raw["grade_high"] = disease.grade_high
    raw["hr_rr"] = 60000/v.g_RRINTERV_mean
    raw["hr_relative"] = raw.hr_rr-v.v_HRTRATE_mean
    raw["burden_recent"] = v.p_nmeta*v.x_med_start_r1
    raw["short_interval"] = v.x_med_start_r1*v.x_rad_end_r1
    for col in ("WEIGHT","HRTRATE","ECOG","pulse","shock","RRINTERV","QTCFTIME"):
        a, b = visits["early__"+col], visits["later__"+col]
        raw["change_"+col] = 100*(b/a-1) if col=="WEIGHT" else b-a
    raw["later_ecog"] = visits["later__ECOG"]
    raw["later_shock"] = visits["later__shock"]

    # Coded histories and surveys supervise pretraining only on training patients.
    aux = pd.DataFrame(index=ids)
    if split == "train":
        codes = pd.read_csv(root/"train.csv",dtype={ID:str},
                            usecols=lambda c: c==ID or c.startswith(AUX_PREFIX)).set_index(ID)
        aux = np.log1p(codes.reindex(ids).fillna(0).clip(lower=0))
        aux = aux.join(v[[f"q_SCORE{k}_mean" for k in range(1,6)]])
    return meta, raw.replace([np.inf,-np.inf],np.nan), encoder, aux, flags

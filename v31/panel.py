"""Patient-local clinical and historical sequence features.

Dates are relative to index day 0. Require completion strictly before day 0
for duration, recorded response, reason and chronological transitions. Do
not infer treatment lines or assign a clinical meaning to anonymized codes.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from v23.panel import CODES, SITES, DOMAINS, scheduled

ID = "USUBJID"
START, END = "PTMEDSTARTDAY", "PTMEDENDDAY"
CLASS, SET, RESPONSE, REASON = "PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"
MED = (START, END, CLASS, SET, RESPONSE, REASON)
LEVELS = {CLASS: range(1, 7), SET: range(1, 4), RESPONSE: range(1, 5), REASON: range(1, 3)}
CATEGORICAL = tuple(CODES)
# Every numeric column is patient-local; no fitting in this module.
UNORDERED = ("n_started", "n_completed", "n_classes", "duration_logmean",
             "duration_logmax", "completed_recency", "start_recency",
             *(f"{c}_{k}_count" for c, levels in LEVELS.items() for k in levels))
SEQUENCE = ("n_ordered_pairs", "switch_fraction", "last_pair_gap", "last_pair_duration_delta",
            "latest_duration", "prior_duration",
            *(f"first_class_{k}" for k in LEVELS[CLASS]),
            *(f"last_class_{k}" for k in LEVELS[CLASS]),
            *(f"transition_{a}_{b}" for a in LEVELS[CLASS] for b in LEVELS[CLASS]))


def _log_count(n):
    return float(np.log1p(n))


def history(ids, table):
    if (not ids.is_unique or ids.hasnans or not {ID, *MED}.issubset(table)
            or not table[ID].isin(ids).all()):
        raise ValueError("Invalid patient-local medication history")
    # Ignore all unrelated fields and exact duplicated rows. Rows without
    # a known pre-index start are not assumed to be history.
    r = table.loc[:, [ID, *MED]].copy()
    for c in MED:
        r[c] = pd.to_numeric(r[c], errors="raise")
    r = r.loc[np.isfinite(r[START]) & r[START].lt(0)].copy()
    # Canonicalize unknown nominal codes and end dates BEFORE deduplication.
    # A post-index end is indistinguishable from no end at the cutoff.
    for c, levels in LEVELS.items():
        r[c] = r[c].where(r[c].isin(levels))
    valid = np.isfinite(r[END]) & r[END].lt(0) & r[END].ge(r[START])
    r[END] = r[END].where(valid)
    r[[RESPONSE, REASON]] = r[[RESPONSE, REASON]].where(valid, np.nan)
    r = r.drop_duplicates()
    ordered = {}
    aggregate = {}
    for pid, g in r.groupby(ID, sort=False):
        done = g.loc[g[END].notna()]
        # No end date known at index: response and stop reason not admissible.
        u = dict(n_started=_log_count(len(g)), n_completed=_log_count(len(done)),
                 n_classes=_log_count(g[CLASS].nunique()),
                 start_recency=_log_count(-g[START].max()))
        durations = np.log1p(done[END]-done[START])
        u.update(duration_logmean=float(durations.mean()), duration_logmax=float(durations.max()),
                 completed_recency=_log_count(-done[END].max()) if len(done) else np.nan)
        for c, levels in LEVELS.items():
            source = done if c in (RESPONSE, REASON) else g
            for level in levels:
                # Unknown responses are not coded as absence of a response.
                u[f"{c}_{level}_count"] = (_log_count(source[c].eq(level).sum())
                                          if source[c].notna().any() else np.nan)
        aggregate[pid] = u
        # Keep entire start-day episodes. Do not invent an ordering inside
        # a simultaneous start, and do not bridge an incomplete/ambiguous
        # group when forming a transition. Multiple records are admissible
        # only if every record has the same known class and same known end.
        groups = []
        for day, rows in g.groupby(START, sort=True):
            codes = rows[CLASS]
            complete = rows[END].notna().all()
            single = codes.notna().all() and codes.nunique() == 1
            groups.append((float(day), float(rows[END].iloc[0]),
                           int(codes.iloc[0])) if complete and single and
                          rows[END].nunique() == 1 else (float(day), np.nan, None))
        q = {c: np.nan for c in SEQUENCE}
        q["n_ordered_pairs"] = 0.
        for stem, episode in (("first", groups[0]), ("last", groups[-1])):
            if episode[2] is not None:
                for k in LEVELS[CLASS]:
                    q[f"{stem}_class_{k}"] = float(episode[2] == k)
        # Require strict non-overlap; a same-day stop/start has unknown order.
        transitions = [(a, b) for a, b in zip(groups, groups[1:])
                       if a[2] is not None and b[2] is not None and a[1] < b[0]]
        q["n_ordered_pairs"] = _log_count(len(transitions))
        if transitions:
            q["switch_fraction"] = float(np.mean([a[2]!=b[2] for a,b in transitions]))
            for a in LEVELS[CLASS]:
                for b in LEVELS[CLASS]:
                    q[f"transition_{a}_{b}"] = _log_count(sum(
                        left[2]==a and right[2]==b for left,right in transitions))
        # Recency features use only the latest chronological pair; don't
        # describe an older pair as the last episode if a later one is ambiguous.
        last = groups[-1]
        if last[2] is not None:
            q["latest_duration"] = _log_count(last[1]-last[0])
        if len(groups)>1:
            previous = groups[-2]
            if previous[2] is not None and last[2] is not None and previous[1] < last[0]:
                q["prior_duration"] = _log_count(previous[1]-previous[0])
                q["last_pair_duration_delta"] = q["latest_duration"]-q["prior_duration"]
                q["last_pair_gap"] = _log_count(last[0]-previous[1])
        ordered[pid] = q
    u = pd.DataFrame.from_dict(aggregate, orient="index").reindex(index=ids, columns=UNORDERED)
    s = pd.DataFrame.from_dict(ordered, orient="index").reindex(index=ids, columns=SEQUENCE)
    # No history is an unknown biological history, not necessarily no prior
    # therapy: only the documented counts are zero. No missingness indicators.
    u[["n_started","n_completed","n_classes"]] = u[["n_started","n_completed","n_classes"]].fillna(0.)
    s["n_ordered_pairs"] = s["n_ordered_pairs"].fillna(0.)
    return u.astype(float).add_prefix("hist_"), s.astype(float).add_prefix("seq_")


def load(engine, root, split="train"):
    root = Path(root)
    p = engine.read_table(root/f"{split}.csv").set_index(ID)
    if p.empty or not p.index.is_unique or p.index.hasnans or not p.STUDYTYPE.isin([1,2]).all():
        raise ValueError("Invalid patient cohort")
    if split == "train":
        if (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
                or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(99).all()):
            raise ValueError("Invalid landmark training labels")
    elif {"PROGRESS", "PROGRESSDAY"}.intersection(p):
        raise ValueError("Unexpected query outcomes")
    tabs = {k: engine.read_table(root/split/f"{k}.csv") for k in (*engine.VISITS, "PriorMED")}
    if any(not f[ID].isin(p.index).all() or {"PROGRESS", "PROGRESSDAY"}.intersection(f)
           for f in tabs.values()):
        raise ValueError("Invalid side table")
    x = p.reindex(columns=CODES).mask(lambda f:f.isin([97,98,99]))
    sites = p.reindex(columns=SITES).where(lambda f:f.isin([0,1]))
    x = x.join(sites)
    x["site_count"] = sites.sum(axis=1, min_count=len(SITES))
    day = p.STAGEINITDAY
    x["diagnosis_log_days"] = np.log1p(-day.where(day<=0))
    # Common day-99 clinical features from a fixed sparse schedule, shared
    # by both controls. No visit counts or schedule timing as predictors.
    for name, cols in (("VS",("bmi","weight_pct","pulse_pressure","HRTRATE_mean")),
                       ("ECOG",("ECOG_first","ECOG_last","ECOG_worst","ECOG_change"))):
        day,_ = engine.VISITS[name]
        v = engine.visit_features(name, scheduled(tabs[name],day)).reindex(index=p.index,columns=cols)
        x = x.join(v)
    u,s = history(p.index, tabs["PriorMED"])
    common = x.join(u).astype(float).replace([np.inf,-np.inf],np.nan)
    expanded = common.join(s).astype(float).replace([np.inf,-np.inf],np.nan)
    counts = {k:tabs[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
              for k,(day,_) in engine.VISITS.items()}
    flags = pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
        surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),therapy2=p.THERAPY2.eq(1)),index=p.index)
    if tuple(flags.columns)!=DOMAINS or not common.index.equals(p.index):
        raise ValueError("Invalid domain flags")
    return p, flags, {"unordered":common, "sequence":expanded}

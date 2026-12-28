"""Patient-local day-99 features. All population estimates are made later."""
from pathlib import Path

import numpy as np
import pandas as pd

ID = 'USUBJID'
LABELS = ['PROGRESSDAY', 'PROGRESS']
LANDMARK = 99
SITES = [f'METALOC{i}' for i in range(1, 7)]
CATEGORIES = ['AGEGROUP', 'MENOSTAT', 'STAGEINIT', 'STAGEBSL', 'HISTGRAD',
              'LOC', 'META', 'RECSTATUS1', 'RECSTATUS2', 'RECSTATUS3']
VISITS = {
    'VS': ('VSTESTDAY', 'WEIGHT', 'HEIGHT', 'HRTRATE', 'SYSBP', 'DIABP'),
    'ECOG': ('ECOGDAY', 'ECOG'),
    'ECG': ('ECGDAY', 'EGHEARTRAT', 'QTCFTIME'),
    'QS1': ('QSDAY', 'SCORE1', 'SCORE2', 'SCORE3'),
    'QS2': ('QSDAY', 'SCORE4', 'SCORE5'),
}
HISTORY = {
    'PriorMED': ('PTMEDSTARTDAY', 'PTMEDENDDAY', 'PTMEDNAM', 'PTMEDSET',
                 'PTMEDBRESP', 'PTMEDREAS'),
    'PriorRAD': ('RADIOSTARTDAY', 'RADIOENDDAY', 'RADIOSET', 'RADIOLOC'),
    'PriorSUR': ('SURGERYDAY', 'SURGERYRESIDIS'),
}
TABLES = {**VISITS, **HISTORY}
CONTEXT = ['AEACNRIB', 'THERAPY1', 'THERAPY2', 'THERAPY3', 'THERAPY4']
COUNTS = ['SAECOUNT', 'CTCCOUNT', 'MHCOUNT', 'CMCOUNT']


def read_rows(path, required, optional=()):
    columns = list(pd.read_csv(path, nrows=0))
    missing = {ID, *required} - set(columns)
    if missing:
        raise ValueError(f'Missing fields in {path}: {sorted(missing)}')
    if set(LABELS).intersection(columns) - set(required):
        raise ValueError(f'Outcome in query or auxiliary data: {path}')
    use = [ID, *required, *(name for name in optional if name in columns)]
    frame = pd.read_csv(path, usecols=use, dtype={ID: str})
    if frame[ID].isna().any():
        raise ValueError(f'Missing patient ID in {path}')
    for c in use[1:]:
        s = pd.to_numeric(frame[c], errors='raise').astype(float)
        if np.isinf(s).any() or (c.endswith('DAY') and c not in LABELS and s.gt(LANDMARK).any()):
            raise ValueError(f'Nonfinite or post-landmark value in {path}, {c}')
        frame[c] = s
    return frame


def visits(blocks, ids, tables):
    counts = {}
    summaries = {}
    for name, (day, *fields) in VISITS.items():
        raw = tables[name]
        # Each distinct date contributes once, even for replicated measurements.
        daily = raw.groupby([ID, day], sort=True)[fields].median()
        if name in ('VS', 'ECG'):
            daily = daily.where(daily > 0)
        if name == 'ECOG':
            daily = daily.where(daily.ge(0) & daily.le(4))
        g = daily.groupby(level=0, sort=False)
        counts[name] = g.size().reindex(ids, fill_value=0)
        first, last, median = g.first(), g.last(), g.median()
        change = (last - first).where(g.count().ge(2))
        for key in fields:
            summaries[key] = pd.DataFrame(dict(first=first[key], last=last[key],
                change=change[key], level=median[key]), index=ids)
        if name == 'ECOG':
            blocks['status']['ecog_worst'] = g.max()['ECOG'].reindex(ids)

    status, measures = blocks['status'], blocks['measures']
    for stat in ('first', 'last', 'change'):
        status['ecog_' + stat] = summaries['ECOG'][stat]
    w = summaries['WEIGHT']
    status['weight_pct'] = 100 * w.change / w['first']
    status['weight_loss'] = (-status['weight_pct']).clip(lower=0)
    status['bmi'] = w['first'] / (summaries['HEIGHT'].level / 100)**2
    heart = summaries['HRTRATE']
    ecg = summaries['EGHEARTRAT']
    status['pulse'] = pd.concat([heart.level, ecg.level], axis=1).mean(axis=1)
    status['pulse_sbp'] = status['pulse'] / summaries['SYSBP'].level
    measures['pulse_pressure'] = summaries['SYSBP'].level - summaries['DIABP'].level
    for key in ('HRTRATE', 'SYSBP', 'DIABP', 'EGHEARTRAT', 'QTCFTIME',
                'SCORE1', 'SCORE2', 'SCORE3', 'SCORE4', 'SCORE5'):
        measures[key + '_level'] = summaries[key].level
        measures[key + '_change'] = summaries[key].change
    return counts


def history(blocks, ids, tables):
    hist, core = blocks['history'], blocks['disease']
    for name, (start, *_) in HISTORY.items():
        f = tables[name].drop_duplicates()
        hist[name + '_count'] = np.log1p(f.groupby(ID).size().reindex(ids, fill_value=0))
        age = LANDMARK - f.groupby(ID)[start].max()
        hist[name + '_recent'] = (365 / (365 + age)).reindex(ids)
        if name == 'PriorMED':
            end = f.PTMEDENDDAY
            complete = end.ge(f.PTMEDSTARTDAY)
            duration = (end - f.PTMEDSTARTDAY).where(complete)
            hist['duration'] = np.log1p(duration.groupby(f[ID]).max()).reindex(ids)
            hist['classes'] = f.groupby(ID).PTMEDNAM.nunique().reindex(ids, fill_value=0)
            recent = 365 / (365 + LANDMARK - end.where(complete))
            hist['last_end'] = recent.groupby(f[ID]).max().reindex(ids)
            flag = complete & (f.PTMEDREAS.eq(1) | f.PTMEDBRESP.eq(4))
            core['prior_flag'] = flag.groupby(f[ID]).max().reindex(ids, fill_value=False).astype(float)
            core['prior_flag_recent'] = recent.where(flag).groupby(f[ID]).max().reindex(ids).fillna(0.)
            core['sites_prior_flag'] = core['sites'] * core['prior_flag']
            f = f.copy()
            for col in ('PTMEDREAS', 'PTMEDBRESP'):
                f[col] = f[col].where(complete)
            codes = {'PTMEDNAM': 6, 'PTMEDSET': 3, 'PTMEDBRESP': 4, 'PTMEDREAS': 2}
        elif name == 'PriorRAD':
            codes = {'RADIOSET': 3, 'RADIOLOC': 6}
        else:
            codes = {'SURGERYRESIDIS': 1}
        for col, top in codes.items():
            for value in range(1, top + 1):
                count = f[col].eq(value).groupby(f[ID]).sum().reindex(ids, fill_value=0)
                hist[f'{col}_{value}'] = np.log1p(count)


def make_panel(p, tables):
    """Only selected baseline fields and within-patient measurements enter X."""
    if set(LABELS).intersection(p):
        raise ValueError('Strip outcomes before feature construction')
    blocks = {key: {} for key in ('disease', 'baseline', 'history', 'status', 'measures', 'context')}
    core = blocks['disease']
    sites = p[SITES].where(p[SITES].isin([0, 1]))
    core.update({k: sites[k] for k in SITES})
    core['sites'] = sites.sum(axis=1, min_count=1)
    core['multi_site'] = core['sites'].ge(3).astype(float).where(core['sites'].notna())
    grade = p.HISTGRAD.where(p.HISTGRAD.isin([1, 2, 3]))
    core['grade'] = grade
    core['grade_sites'] = grade * core['sites']
    interval = (-p.STAGEINITDAY).clip(lower=0)
    core['stage_interval'] = np.log1p(interval)
    core['stage_recent'] = 365 / (365 + interval)
    core['stage8'] = p.STAGEINIT.eq(8).astype(float).where(p.STAGEINIT.lt(97))
    core['stage_other_interval'] = (1 - core['stage8']) * core['stage_interval']
    for c in CATEGORIES:
        blocks['baseline']['cat_' + c] = p[c].mask(p[c].isin([97, 98, 99]))
    for c in CONTEXT:
        if c in p:
            blocks['context']['cat_' + c] = p[c].mask(p[c].isin([97, 98, 99]))
    for c in COUNTS:
        if c in p:
            blocks['context'][c] = np.log1p(p[c].clip(lower=0))
    history(blocks, p.index, tables)
    n = visits(blocks, p.index, tables)
    flags = pd.DataFrame({'monitored': (n['VS'] >= 3) & (n['ECG'] >= 2) & (n['ECOG'] >= 2),
                          'surveys': (n['QS1'] > 0) | (n['QS2'] > 0),
                          'therapy2': p['THERAPY2'].eq(1) if 'THERAPY2' in p else False},
                         index=p.index)
    frames = {k: pd.DataFrame(v, index=p.index, dtype=float) for k, v in blocks.items()}
    return pd.concat(frames, axis=1).replace([np.inf, -np.inf], np.nan), flags


def load_panel(root, split):
    if split not in ('train', 'test'):
        raise ValueError('Expected train or test')
    root = Path(root)
    fields = ['STUDYTYPE', 'STAGEINITDAY', *CATEGORIES, *SITES]
    if split == 'train':
        fields.extend(['THERAPY2', *LABELS])
    p = read_rows(root / (split + '.csv'), fields,
                  [c for c in CONTEXT + COUNTS if c not in fields]).set_index(ID)
    if p.empty or not p.index.is_unique or not p.STUDYTYPE.isin([1, 2]).all():
        raise ValueError('Invalid cohort')
    if split == 'train' and (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0, 1]).all()
                             or not p.PROGRESSDAY.gt(LANDMARK).all()):
        raise ValueError('Invalid day-99 registry outcomes')
    tables = {}
    for name, cols in TABLES.items():
        f = read_rows(root / split / f'{name}.csv', cols)
        if not f[ID].isin(p.index).all():
            raise ValueError(f'Unmatched patient in {name}')
        tables[name] = f
    x, flags = make_panel(p.drop(columns=LABELS, errors='ignore'), tables)
    return p, x, flags

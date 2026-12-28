"""Source-fitted, block-balanced patient distances. No outcome use here."""
from collections import Counter
import numpy as np
import pandas as pd
from v48 import data

BASE = ('clinical', 'physiology', 'broad')
HISTORY = ('recording', 'timing', 'codes', 'response')
BLOCKS = BASE + HISTORY
RESPONSE = {'PriorMED:PTMEDBRESP', 'PriorSUR:SURGERYRESIDIS'}


def numeric_values(frame, col, a, b):
    s = frame.loc[a, col].to_numpy(float)
    q = frame.loc[b, col].to_numpy(float)
    finite = s[np.isfinite(s)]
    if len(finite) < 10 or len(finite)-max(Counter(finite).values()) < 3:
        return None
    lo, hi = np.quantile(finite, [.05, .95])
    if hi <= lo:
        lo, hi = finite.min(), finite.max()
    if hi <= lo:
        return None
    v = np.concatenate([s, q])
    v[~np.isfinite(v)] = np.nan
    return np.clip((v-lo)/(hi-lo), 0, 1).astype(np.float32)


def nominal_values(frame, col, a, b):
    s = frame.loc[a, col].replace([np.inf,-np.inf], np.nan)
    counts = s.value_counts()
    levels = counts[counts >= 5].index
    if len(levels) < 2:
        return None
    v = frame.loc[a.append(b), col]
    # Integer indices of source-supported categories; unknown is missing.
    return pd.Categorical(v, categories=levels).codes


def profiles(records, a, b):
    frequency = Counter(c for i in a for c in records.get(i, {}))
    levels = sorted(c for c, n in frequency.items() if n >= 5)
    other = any(n < 5 for n in frequency.values())
    if len(levels) < 2:
        return None
    columns = {c:k for k,c in enumerate(levels)}
    arr = np.zeros((len(a)+len(b), len(levels)+int(other)), np.float32)
    for j, ident in enumerate(a.append(b)):
        for code, count in records.get(ident, {}).items():
            k = columns.get(code, len(levels) if other else None)
            if k is not None:
                arr[j,k] += count
    # If an unsupported category appears with no source OTHER bucket, ignore
    # that field for this patient rather than distort its composition.
    if not other:
        for j, ident in enumerate(a.append(b)):
            if any(c not in columns for c in records.get(ident, {})):
                arr[j] = 0
    total = arr.sum(1)
    valid = total > 0
    arr[valid] /= total[valid,None]
    return np.sqrt(arr), valid


def group_distance(coordinates, n, qn):
    """Average coordinates with source-estimated neutral missing distances."""
    shape = (n+qn, n)
    num = np.zeros(shape, np.float32)
    den = np.zeros(shape, np.float32)
    used = 0
    for kind, value in coordinates:
        if value is None:
            continue
        if kind == 'numeric':
            observed = np.isfinite(value)
            d = np.abs(value[:,None]-value[None,:n])
        elif kind == 'nominal':
            observed = value >= 0
            d = value[:,None] != value[None,:n]
        else:
            p, observed = value
            d = np.clip(1-p@p[:n].T, 0, 1)
        valid = observed[:,None] & observed[None,:n]
        num += np.where(valid, d, 0)
        den += valid
        used += 1
    if not used:
        return None
    # Exclude diagonal when estimating the neutral distance.
    rows = np.arange(n)
    total = den[:n].sum(dtype=np.float64)-den[rows,rows].sum(dtype=np.float64)
    if total <= 0:
        return None
    neutral = float((num[:n].sum(dtype=np.float64)-num[rows,rows].sum(dtype=np.float64))/total)
    neutral = float(np.clip(neutral,0,1))
    coverage_s = total/(n*(n-1)*used)
    coverage_q = float(den[n:].mean(dtype=np.float64)/used)
    dist = np.clip((num+(used-den)*neutral)/used,0,1)
    dist[rows,rows] = 0
    return dist, dict(coordinates=used, neutral=neutral, source_coverage=coverage_s, query_coverage=coverage_q)


def build(cohort, a, b):
    if not a.is_unique or not b.is_unique or len(a.intersection(b)) or len(a)<2 or not len(b):
        raise ValueError('Invalid metric partition')
    groups = {k:{} for k in BLOCKS}
    def add(block, subgroup, kind, value):
        if value is not None:
            groups[block].setdefault(subgroup,[]).append((kind,value))
    clinical = cohort.numeric['clinical']
    for col in clinical:
        block = 'clinical' if col=='STAGEINITDAY' else 'physiology'
        add(block, col.split(':')[0] if block=='physiology' else 'static',
            'numeric', numeric_values(clinical,col,a,b))
    for col in cohort.nominal['clinical']:
        add('clinical','static','nominal',nominal_values(cohort.nominal['clinical'],col,a,b))
    broad = cohort.numeric['broad']
    for col in broad:
        family = next((f for f in data.FAMILIES if col.startswith(f+'_')), 'counts')
        add('broad',family,'numeric',numeric_values(broad,col,a,b))
    for col in cohort.nominal['broad']:
        add('broad','actions','nominal',nominal_values(cohort.nominal['broad'],col,a,b))
    hist = cohort.numeric['history']
    for col in hist:
        table,field = col.split(':')
        if field=='duration_sum':
            frame = pd.DataFrame({col:hist[col]/hist[table+':records'].replace(0,np.nan)})
            # Patient-local mean per recorded row, not total exposure.
        else:
            frame = hist
        block = 'recording' if field=='records' else 'timing'
        add(block,table,'numeric',numeric_values(frame,col,a,b))
    for field,records in cohort.history_codes.items():
        add('response' if field in RESPONSE else 'codes',field.split(':')[0],
            'profile',profiles(records,a,b))
    source,query,audit = {},{},[]
    for block, subsets in groups.items():
        distances = []
        for subgroup,items in subsets.items():
            result = group_distance(items,len(a),len(b))
            if result is not None:
                d,details=result
                distances.append(d)
                audit.append(dict(block=block,subgroup=subgroup,**details))
        if distances:
            d = np.mean(distances,axis=0,dtype=np.float32)
            if not np.isfinite(d).all():
                raise ValueError('Nonfinite distance')
            source[block],query[block]=d[:len(a)],d[len(a):]
    if not set(BASE).intersection(source):
        raise ValueError('No supported base similarity')
    return source,query,audit

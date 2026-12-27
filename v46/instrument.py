"""Strictly scoped in-memory registry fold adapters for the pinned V13."""
import ast
import hashlib

from v20.build import instrument as capture_source
from v24.instrument import ROOT_LINE, HAZARD_CHECK, replace_one

COMPACT_ORIGINAL = '''def our_members():
    bag = lambda cols: Bag(lambda s: Horizons(cols=cols, horizons=H7, seed=s), seeds=(0, 1, 2))
    return {"hz_clin": Imputed(bag(CLIN), CLIN), "hz_meas": Imputed(bag(CLIN_MEAS), CLIN_MEAS),
            "pair": Imputed(PairLogit(cols=CLIN, l2=0.5), CLIN)}'''
COMPACT_ADAPTED = '''def our_members(keep=None):
    clin = CLIN if keep is None else [c for c in CLIN if c in keep]
    clin_meas = CLIN_MEAS if keep is None else [c for c in CLIN_MEAS if c in keep]
    if not clin or not clin_meas:
        raise ValueError("V46 empty source-supported compact head")
    if keep is not None:
        print("V46 compact source-unsupported columns:", [c for c in CLIN_MEAS if c not in keep], flush=True)
    bag = lambda cols: Bag(lambda s: Horizons(cols=cols, horizons=H7, seed=s), seeds=(0, 1, 2))
    return {"hz_clin": Imputed(bag(clin), clin), "hz_meas": Imputed(bag(clin_meas), clin_meas),
            "pair": Imputed(PairLogit(cols=clin, l2=0.5), clin)}'''
COMPACT_LOOP = '    for n, m in our_members().items():'
HAZARD_ABSENT = (
    'q_SCORE1_first','q_SCORE1_mean','q_SCORE2_first','q_SCORE2_mean','q_SCORE2_last','q_SCORE3_mean',
    'q_SCORE4_mean','q_SCORE5_first','q_SCORE5_mean','q_QS1_NET_first','q_QS1_NET_mean','q_QS2_NET_first',
    'q_QS2_NET_mean','q_GLOBAL_RESERVE_mean','q_GLOBAL_RESERVE_first','q_GLOBAL_RESERVE_last',
    'q_GLOBAL_RESERVE_delta','q_ecog_x_symp','q_ecog_x_res')
DK_ABSENT = ('qs_SCORE1_bl','qs_SCORE2_bl','qs_SCORE5_bl','qs_SCORE1_chg','qs_SCORE3_chg')


def compact_source(source):
    tree=ast.parse(source)
    found=[]
    for node in tree.body:
        if isinstance(node,ast.For) and isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Attribute) and node.iter.func.attr=='items':
            try: value=ast.literal_eval(node.iter.func.value)
            except (ValueError,TypeError,SyntaxError): continue
            if isinstance(value,dict) and 'our_heads.py' in value:
                found.append((node.iter.func.value,value))
    if len(found)!=1:
        raise ValueError('Unexpected embedded compact module layout')
    node,modules=found[0]
    old=ast.get_source_segment(source,node)
    code=modules['our_heads.py']
    # Reviewed source uses training-only usable(F) and reindexes query to it.
    if code.count('    F, FT = F[keep], FT.reindex(columns=keep)')!=1:
        raise ValueError('Unexpected compact training/query selection')
    code=replace_one(code,COMPACT_ORIGINAL,COMPACT_ADAPTED)
    code=replace_one(code,COMPACT_LOOP,'    for n, m in our_members(keep).items():')
    compile(code,'v46_our_heads.py','exec')
    modules['our_heads.py']=code
    return replace_one(source,old,repr(modules))


def survey_schema(source, domain):
    if domain=='surveys=0':
        marker='    Xte1 = F_te.iloc[idx1][cols].astype(float).values'
        hook=f'''    _v46_absent = [c for c in cols if c not in F_te.columns]
    if not F_te.columns.is_unique or set(_v46_absent) != set({HAZARD_ABSENT!r}):
        raise ValueError("V46 unexpected survey-free hazard query schema: " + repr(_v46_absent))
    if not set(_v46_absent).issubset(F_tr.columns):
        raise ValueError("V46 missing hazard source columns")
    print("V46 survey-free hazard query as NaN:", repr(_v46_absent), flush=True)
    F_te = F_te.reindex(columns=[*F_te.columns, *_v46_absent])
'''
        source=replace_one(source,marker,hook+marker)
    elif domain=='surveys=1':
        marker='    dk_ms = dk.members()'
        hook=f'''
    if not A_dk_tr.columns.is_unique or not A_dk_te.columns.equals(A_dk_tr.columns):
        raise ValueError("Unexpected V46 DK train/query layout")
    if set(dk_ms) != {{"dk_cox", "dk_et"}}:
        raise ValueError("Unexpected V46 DK members")
    _v46_absent = [c for c in dk.DK if c not in A_dk_tr.columns]
    if set(_v46_absent) != set({DK_ABSENT!r}) or len(_v46_absent) != {len(DK_ABSENT)}:
        raise ValueError("Unexpected V46 DK source columns: " + repr(_v46_absent))
    _v46_cols = [c for c in dk.DK if c in A_dk_tr.columns]
    if not _v46_cols or len(set(dk.DK)) != len(dk.DK):
        raise ValueError("Invalid V46 DK source columns")
    for _v46_name, _v46_member in dk_ms.items():
        if (type(_v46_member).__name__ != "Pct" or
            type(_v46_member.inner).__name__ != {{"dk_cox":"Cox2", "dk_et":"ETMartImputed"}}[_v46_name] or
            list(_v46_member.inner.cols) != list(dk.DK)):
            raise ValueError("Unexpected V46 DK estimator layout")
        _v46_member.inner.cols = list(_v46_cols)
    print("V46 DK source-absent survey columns:", repr(_v46_absent), flush=True)
'''
        source=replace_one(source,marker,marker+hook.rstrip('\n'))
    return source


def worker(source,domain=None):
    # v20 capture_source verifies the entire pinned SHA before modifying.
    out=capture_source(source)
    out=replace_one(out,ROOT_LINE,'\nROOT = Path.cwd()\n')
    out=replace_one(out,HAZARD_CHECK,'''    if not np.isfinite(c_dh) or not 0 <= c_dh <= 1:
        raise ValueError("V46 invalid hazard C-index")
    if c_dh <= 0.635:
        print(f"V46 replay only: hazard C-index {c_dh} below full-data benchmark", flush=True)''')
    marker='    n_tr, n_te1, n_te2 = len(train), len(idx1), len(idx2)'
    out=replace_one(out,marker,marker+'''
    if n_te1 or n_te2 != len(test) or not train["STUDYTYPE"].eq(2).all():
        raise ValueError("V46 requires actual registry routing")''')
    out=compact_source(out)
    out=survey_schema(out,domain)
    compile(out,'v46_registry_reference.py','exec')
    return out


def digest(code):
    return hashlib.sha256(code.encode()).hexdigest()

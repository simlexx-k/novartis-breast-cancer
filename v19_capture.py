"""Record the seven registry components at V13's prediction boundary."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import hashlib
import sys

ID = "USUBJID"


def fold_source(source):
    """Keep every outer fold, including those below V13's full-data benchmark."""
    check = '    assert c_dh > 0.635, f"C3_DiscreteHaz check failed: {c_dh}"'
    if source.splitlines().count(check)!=1:
        raise ValueError("Unexpected V13 discrete hazard check")
    diagnostic = """    if not np.isfinite(c_dh) or not 0 <= c_dh <= 1:
        raise ValueError(f"Invalid C3_DiscreteHaz C-index {c_dh}")
    if c_dh <= 0.635:
        print(f"Replay only: C3_DiscreteHaz {c_dh} below or equal to full-data benchmark 0.635", flush=True)"""
    return source.replace(check,diagnostic,1)


def combine(frame, weights, omit=None):
    # Match V13's order of summation and its second ranking of every member.
    total = sum(w * frame[k].rank(pct=True).to_numpy() for k,w in weights.items() if k!=omit)
    return pd.Series(total,index=frame.index).rank(pct=True)


def capture(source, weights, ids, output):
    marker = "    pred_map = pd.Series(pred, index=test[ID].values)"
    if source.count(marker)!=1:
        raise ValueError("Unexpected V13 prediction boundary")
    records = []

    def record(test, idx, members, actual):
        order = pd.Index(test[ID].to_numpy()[idx].astype(str))
        if (not order.equals(ids) or list(actual.items())!=list(weights.items())
                or set(members)!=set(weights)):
            raise ValueError("Unexpected registry order or members")
        records.append(pd.DataFrame({k:np.asarray(members[k],float) for k in weights},index=ids))

    hook = "    _record_registry(test, idx2, t2s, W_T2)\n"
    env = dict(__name__="__main__",__file__="reference.py",_record_registry=record)
    exec(compile(source.replace(marker,hook+marker),"reference.py","exec"),env)
    frame, = records
    ref = pd.read_csv(output,dtype={ID:str},converters={"prediction":float}).set_index(ID)
    if not ref.index.is_unique or set(ref.index)!=set(ids):
        raise ValueError("Invalid reference IDs")
    frame["reference"] = ref.prediction
    if not np.isfinite(frame.to_numpy()).all() or not combine(frame,weights).equals(frame.reference):
        raise ValueError("V13 reconstruction failed")
    return frame


if __name__=="__main__":
    os.environ["NBC_DATA"] = os.environ["TMPDIR"] = tempfile.tempdir = str(Path.cwd())
    source = Path("reference.py").read_text()
    expected = sys.argv.pop()
    if hashlib.sha256(source.encode()).hexdigest()!=expected:
        raise ValueError("Unexpected reference")
    # NBC_DATA controls embedded common.py, but V13 has a separate outer finder.
    # Redirect that assignment only in the verified, in-memory fold copy.
    marker = "\nROOT = find_data_root()\n"
    if source.count(marker)!=1:
        raise ValueError("Unexpected V13 data-root assignment")
    source = source.replace(marker, "\nROOT = Path.cwd()\n")
    source = fold_source(source)
    weights = json.loads(Path("weights.json").read_text())
    ids = pd.Index(pd.read_csv("test.csv",dtype={ID:str})[ID])
    capture(source,weights,ids,"submission.csv").to_csv("terms.csv",index_label=ID)

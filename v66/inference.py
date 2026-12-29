"""Full-registry V66 training and within-study submission."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from v63.panel import ID, LABELS
from .panel import panel
from .model import predict


def find_root():
    for root in (Path("/kaggle/input/competitions/novartis-breastcancer"),
                 Path("/kaggle/input/novartis-breastcancer"),Path("data/raw"),Path(".")):
        if all((root/name).is_file() for name in ("train.csv","test.csv","sample_submission.csv")):
            return root
    raise FileNotFoundError("Attach the Novartis competition data")


def submit(root, output="submission.csv"):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    p,x,enc,aux,_ = panel(root,"train")
    q,z,query,_,_ = panel(root,"test")
    sample = pd.read_csv(root/"sample_submission.csv",dtype={ID:str})
    if (list(sample.columns) != [ID,"prediction"] or not sample[ID].is_unique
            or set(sample[ID]) != set(q.index)):
        raise ValueError("Unexpected sample submission")
    scores,info = predict(x,enc,aux,p[LABELS],z,query,q.STUDYTYPE)
    result = scores.v66.loc[sample[ID]].rename("prediction")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"submission.csv"
        result.to_csv(path,index_label=ID)
        check = pd.read_csv(path,dtype={ID:str},converters={"prediction":float})
        if (not check[ID].equals(sample[ID]) or not check.prediction.between(0.,1.).all()
                or not np.array_equal(result.to_numpy(),check.prediction.to_numpy())):
            raise ValueError("CSV round trip failed")
        path.replace(output)
    print(f"V66 verified {len(result)} rows, {info}")
    return result

"""Generate an aligned, within-study submission without replacing an existing CSV."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from v63.panel import ID, LABELS, load_panel
from .model import predict


def find_root():
    for root in (Path("/kaggle/input/competitions/novartis-breastcancer"),
                 Path("/kaggle/input/novartis-breastcancer"), Path("data/raw"), Path(".")):
        if all((root/name).is_file() for name in ("train.csv", "test.csv", "sample_submission.csv")):
            return root
    raise FileNotFoundError("Attach the novartis-breastcancer competition data")


def submit(root, output="submission.csv"):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    p, x, _ = load_panel(root, "train")
    q, z, _ = load_panel(root, "test")
    sample = pd.read_csv(root/"sample_submission.csv", dtype={ID: str})
    if (list(sample.columns) != [ID, "prediction"] or not sample[ID].is_unique
            or set(sample[ID]) != set(q.index)):
        raise ValueError("Sample and test IDs disagree")
    scores, info, _ = predict(x, p[LABELS], z, q.STUDYTYPE)
    result = scores.v64.loc[sample[ID]].rename("prediction")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"submission.csv"
        result.to_csv(path, index_label=ID)
        saved = pd.read_csv(path, dtype={ID: str}, converters={"prediction": float})
        if (not saved[ID].equals(sample[ID]) or not saved.prediction.between(0., 1.).all()
                or not np.array_equal(saved.prediction.to_numpy(), result.to_numpy())):
            raise ValueError("V64 submission round trip failed")
        path.replace(output)
    print(f"V64 verified {len(result)} rows, penalties {info}")
    return result

"""Score a frozen V65 student using only test features and a submission template."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from v63.panel import ID, load_panel
from .student import score


def find_root():
    for root in (Path("/kaggle/input/competitions/novartis-breastcancer"),
                 Path("/kaggle/input/novartis-breastcancer"), Path("data/raw"), Path(".")):
        if all((root/name).is_file() for name in ("test.csv", "sample_submission.csv")):
            return root
    raise FileNotFoundError("Attach the Novartis competition data")


def within_study(risk, study):
    if (not risk.index.is_unique or risk.index.hasnans or not risk.index.equals(study.index)
            or not study.isin([1,2]).all() or not np.isfinite(risk.to_numpy()).all()):
        raise ValueError("Invalid scores or study alignment")
    groups = risk.groupby(study)
    return ((groups.rank(method="average")-.5)/groups.transform("size")).rename("prediction")


def submit(model, root, output="submission.csv"):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    q, z, _ = load_panel(root, "test")
    sample = pd.read_csv(root/"sample_submission.csv", dtype={ID: str})
    if (list(sample.columns) != [ID, "prediction"] or not sample[ID].is_unique
            or set(sample[ID]) != set(q.index)):
        raise ValueError("Test IDs disagree with sample")
    result = within_study(score(z, model), q.STUDYTYPE).loc[sample[ID]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"submission.csv"
        result.to_csv(path, index_label=ID)
        check = pd.read_csv(path, dtype={ID:str}, converters={"prediction":float})
        if (not check[ID].equals(sample[ID]) or not check.prediction.between(0,1).all()
                or not np.array_equal(check.prediction.to_numpy(), result.to_numpy())):
            raise ValueError("Submission round trip failed")
        path.replace(output)
    print(f"Verified {len(result)} predictions")
    return result

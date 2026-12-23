"""Fit all training patients and generate predictions for the current test cohort."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, load_split, without_questionnaires
from models import predict_models, blend


def make_submission(root, output):
    root = Path(root)
    patients, train = load_split(root, "train")
    test_patients, test = load_split(root, "test")
    if set(test.columns) != set(train.columns):
        raise ValueError("Train and test feature schema mismatch")
    test = test[train.columns]
    template = pd.read_csv(root / "sample_submission.csv", dtype={ID: str})
    if list(template.columns) != [ID, "prediction"] or not template[ID].is_unique:
        raise ValueError("Invalid submission template")
    if set(template[ID]) != set(test.index):
        raise ValueError("Test IDs differ from submission template")
    pred = predict_models(without_questionnaires(train), without_questionnaires(test), patients)
    if not np.isfinite(pred.to_numpy()).all():
        raise ValueError("Non-finite model output")
    risk = blend(pred, test_patients.STUDYTYPE)
    template["prediction"] = template[ID].map(risk)
    if not np.isfinite(template.prediction).all():
        raise ValueError("Non-finite prediction or missing patient")
    template.to_csv(output, index=False)
    print(f"Wrote {len(template)} predictions to {output}")


if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True, mode=0o700)
    make_submission("data/raw", "artifacts/submission.csv")

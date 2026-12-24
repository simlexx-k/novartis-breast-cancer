"""Fit all training patients and generate predictions for the current test cohort."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, load_split, without_questionnaires
from models import predict_models, blend
from ranking import panel_ranks, rank_candidates


def study_risk(pred, clinical, study, *, study_specific=False):
    """Leave registry ranks at v1 and reduce the trial weight of the wider Cox models."""
    if not pred.index.equals(study.index) or not study.isin([1, 2]).all():
        raise ValueError("Expected aligned study codes 1 (trial) or 2 (registry)")
    if not np.isfinite(pred.to_numpy()).all():
        raise ValueError("Non-finite model output")
    cox = blend(pred, study)
    panel = panel_ranks(clinical, study)
    original = (cox + panel) / 2
    if not study_specific:
        return original
    trial = .25 * cox + .75 * panel
    return original.where(study == 2, trial)


def make_submission(root, output, *, study_specific=False, adjust=None):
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
    train, test = without_questionnaires(train), without_questionnaires(test)
    pred = predict_models(train, test, patients)
    clinical = rank_candidates(train, test, patients, seed=42)
    risk = study_risk(pred, clinical, test_patients.STUDYTYPE, study_specific=study_specific)
    if adjust is not None:
        risk = adjust(risk, train, patients, test, test_patients.STUDYTYPE)
    template["prediction"] = template[ID].map(risk)
    if not np.isfinite(template.prediction).all():
        raise ValueError("Non-finite prediction or missing patient")
    template.to_csv(output, index=False)
    print(f"Wrote {len(template)} predictions to {output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--study", action="store_true")
    variant.add_argument("--pfn", action="store_true")
    args = parser.parse_args()
    Path("artifacts").mkdir(exist_ok=True, mode=0o700)
    name = "study_submission.csv" if args.study else "submission.csv"
    adjust = None
    if args.pfn:
        from pfn import add_pfn
        name, adjust = "pfn_submission.csv", add_pfn
    make_submission("data/raw", Path("artifacts") / name, study_specific=args.study, adjust=adjust)

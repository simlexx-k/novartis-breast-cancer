"""Check the full-fit component on the six local fixture patients."""
from pathlib import Path

import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import features_v3, predict_families, blend_studies

if __name__ == "__main__":
    root = Path("data/raw")
    module = load_probit()
    module.torch.set_num_threads(2)
    train = read_table(root / "train.csv").set_index(ID)
    study = read_table(root / "test.csv").set_index(ID).STUDYTYPE
    # The standalone notebook independently refits the entire 0.71 model.
    sample = pd.read_csv("artifacts/trial_submission.csv", dtype={ID: str}, converters={"prediction": float})
    if not sample[ID].is_unique or set(sample[ID]) != set(study.index):
        raise ValueError("Regenerate the with_pfn sample with make check-trial")
    current = sample.set_index(ID).prediction.loc[study.index]
    raw = predict_families(module, features_v3(module, root, "train"), train,
                           features_v3(module, root, "test"))
    result = blend_studies(module, current, raw, study, .20, .20)
    sample["prediction"] = sample[ID].map(result)
    if not sample.prediction.between(0, 1).all():
        raise ValueError("Invalid predictions")
    sample.to_csv("artifacts/probit_submission.csv", index=False)
    print("Verified", len(sample), "sample rows")
    pure = blend_studies(module, current, raw, study, 1., 1.)
    sample["prediction"] = sample[ID].map(pure)
    sample.to_csv("artifacts/probit_only_submission.csv", index=False)

"""Add the five-seed Clinical Cox Trio to the current registry predictions."""
import numpy as np
import pandas as pd

from features import ID, read_table


def trio_blend(base, registry_risk, study, weight=.5):
    if (not base.index.is_unique or not base.index.equals(study.index)
            or not study.isin([1, 2]).all() or not 0 <= weight <= 1):
        raise ValueError("Invalid study alignment or blend weight")
    registry = study.eq(2)
    old = base[registry]
    if (not old.index.equals(registry_risk.index) or not np.isfinite(base).all()
            or not np.isfinite(registry_risk).all()):
        raise ValueError("Invalid registry predictions")
    result = base.copy()
    result.loc[registry] = (1 - weight) * old.rank(pct=True) + weight * registry_risk.rank(pct=True)
    return result


def registry_adjustment(root, module, trial=None):
    """Reuse the same fitted Trio members for both study recipes when requested."""
    def adjust(base, train, patients, test, study):
        mask = study.eq(2).to_numpy()
        if not mask.any() and trial is None:
            return base
        module.setup(root)
        query = read_table(root / "test.csv").set_index(ID)
        if (list(module.train.index) != list(patients.index)
                or not query.index.equals(study.index) or not query.STUDYTYPE.equals(study)):
            raise ValueError("Trio inputs differ from baseline inputs")
        query.index = query.index.astype("string")
        views = module.views(query, "test")
        use_trial = trial is not None and (~mask).any()
        studies = ((2,) if mask.any() else ()) + ((1,) if use_trial else ())
        predict = module.fit_predict(np.arange(len(patients)), query, views,
                                     studies, seeds=(512, 539, 584, 617, 701))
        result = base.copy()
        if mask.any():
            risk = pd.Series(predict(2, mask), index=study.index[mask])
            result = trio_blend(base, risk, study)
        if use_trial:
            block = base.iloc[~mask]
            risk = trial(block, predict(1, ~mask), module, views["core"].iloc[~mask])
            if not risk.index.equals(block.index) or not np.isfinite(risk).all():
                raise ValueError("Invalid trial predictions")
            result.iloc[~mask] = risk.to_numpy()
        return result
    return adjust


if __name__ == "__main__":
    from pathlib import Path
    from peak_reference import load_trio
    from predict import make_submission

    root = Path("data/raw")
    make_submission(root, "artifacts/trio_submission.csv", adjust=registry_adjustment(root, load_trio()))

"""Generate the local, two-study candidate and assert the registry predictions stay fixed."""
import argparse
from pathlib import Path

import pandas as pd

from features import ID
from peak_reference import load_opponent_cox, load_trio, load_wide
from predict import make_submission
from trial_branch import TRIAL_WEIGHTS, trial_adjustment
from trial_pfn import compact_trial_pfn
from trio_candidate import registry_adjustment


def check_registry(root, original, candidate):
    test = pd.read_csv(root / "test.csv", dtype={ID: str}).set_index(ID)
    old = pd.read_csv(original, dtype={ID: str}).set_index(ID)
    new = pd.read_csv(candidate, dtype={ID: str}).set_index(ID)
    if not new.index.equals(old.index) or set(new.index) != set(test.index):
        raise ValueError("Candidate patient IDs differ")
    registry = test.index[test.STUDYTYPE.eq(2)]
    pd.testing.assert_frame_equal(old.loc[registry], new.loc[registry], check_exact=True)
    print("Identical registry predictions for", len(registry), "sample patients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", choices=TRIAL_WEIGHTS)
    recipe = parser.parse_args().recipe
    root = Path("data/raw")
    _, _, cox, pfn = TRIAL_WEIGHTS[recipe]
    trial = trial_adjustment(recipe, fitter=load_opponent_cox() if cox else None,
                             pfn=compact_trial_pfn(root, load_wide().compact_features) if pfn else None)
    output = Path("artifacts/trial_submission.csv")
    make_submission(root, output, adjust=registry_adjustment(root, load_trio(), trial))
    check_registry(root, "artifacts/trio_submission.csv", output)

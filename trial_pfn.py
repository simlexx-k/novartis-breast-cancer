"""Compute the compact V13 PFN rank for trial patients only."""
from features import ID, HISTORY, TARGETS, VISITS, read_table
from pfn import load_pfn, pfn_predict


def compact_trial_pfn(root, compact_features):
    def panel(split):
        base = read_table(root / f"{split}.csv")
        tables = {key: read_table(root / split / f"{key}.csv") for key in (*VISITS, *HISTORY)}
        x = compact_features(base.drop(columns=TARGETS, errors="ignore"), tables)
        return base.set_index(ID), x.set_axis(base[ID])

    def predict(ids):
        patients, train = panel("train")
        test, query = panel("test")
        if not test.index[test.STUDYTYPE.eq(1)].equals(ids):
            raise ValueError("Expected only trial patients in the PFN query")
        risks = pfn_predict(load_pfn(seed=19), train, patients, query.loc[ids])
        return risks.rank(pct=True).mean(axis=1)
    return predict

"""Test the frozen candidate under joint exclusions and missing measurement streams."""
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import concordance, pairs
from v70 import source as S
from v72.fit import partition
from v74.evaluate import features
from v79.model import panel79
from v81.evaluate import linear_control
from .evaluate import DEST
from .model import fit82


def measure(kind, key, source, labels, query, truth):
    if not query.index.equals(truth.index):
        raise ValueError("Mismatched evaluation rows")
    ij = pairs(*truth[S.TARGETS].to_numpy().T)
    candidate = fit82(source, labels, query)
    control = linear_control(source, query, labels)
    a, b = concordance(ij, control), concordance(ij, candidate)
    return dict(kind=kind, key=key, n=len(query), linear=a, v82=b, delta=b-a)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    base, tabs = S.load_split("data/raw", "train")
    x = panel79(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    _, flags = features(base, tabs)
    rows = []
    for (therapy, monitor), ix in flags.groupby(["therapy2", "monitored"]).groups.items():
        sel = x.index.isin(ix)
        rows.append(measure("joint", f"{int(therapy)}_{int(monitor)}", x[~sel], y[~sel], x[sel], y[sel]))
    for value in (0, 1):
        sel = x.index.isin(tabs["PriorMED"].USUBJID) == value
        rows.append(measure("medication", str(value), x[~sel], y[~sel], x[sel], y[sel]))
    train, history, test, visits, truth = partition()
    if not test.index.equals(truth.index):
        raise ValueError("Invalid split")
    source = panel79(train, history)
    labels = train.set_index(S.ID)[S.TARGETS]
    for missing in ((), ("QS1", "QS2"), ("VS", "ECG"), ("VS", "ECG", "ECOG", "QS1", "QS2")):
        masked = {k: v.iloc[:0] if k in missing else v for k, v in visits.items()}
        query = panel79(test.assign(STUDYTYPE=1), masked)
        rows.append(measure("removed", "+".join(missing) or "none", source, labels, query,
                            truth.set_axis(query.index)))
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "stress.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

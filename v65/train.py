"""Fit the full-registry student for offline inference. No test patients are read."""
import json
from pathlib import Path

from v63.panel import load_panel, LABELS
from .crossfit import CACHE, signature, path_for, splits, targets, read, _init, _run
from .student import fit_students

MODEL = Path("artifacts/v65/student.json")


def fit():
    p, x, flags = load_panel("data/raw")
    y = p[LABELS]
    CACHE.mkdir(parents=True, exist_ok=True)
    sig = signature()
    loaded = False
    for k, a, b in splits(y):
        path = path_for(a, b, sig)
        if not path.exists() or not path.with_suffix(".sha256").exists():
            if not loaded:
                _init()
                loaded = True
            _run((path, y.loc[a], b, flags.monitored.loc[a]))
        read(path, b)
        print(f"Verified full-training teacher block {k+1}/2", flush=True)
    model = fit_students(x, y, targets(y, sig), controls=False)["v65"]
    MODEL.write_text(json.dumps(model, allow_nan=False)+"\n")
    print(f"Saved {MODEL}, {len(model['scaler']['cols'])} active features")


if __name__ == "__main__":
    fit()

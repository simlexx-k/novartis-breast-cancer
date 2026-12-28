"""Production routing and exact submission format checks."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .panel import ID, LABELS, load_panel
from .model import predict


def find_root():
    for path in (Path('/kaggle/input/competitions/novartis-breastcancer'),
                 Path('/kaggle/input/novartis-breastcancer'), Path('data/raw'), Path('.')):
        if all((path / name).is_file() for name in ('train.csv', 'test.csv', 'sample_submission.csv')):
            return path
    raise FileNotFoundError('Attach the novartis-breastcancer competition data')


def route(scores, study):
    if (not scores.index.equals(study.index) or not study.index.is_unique
            or study.index.hasnans or not study.isin([1, 2]).all()
            or not np.isfinite(scores.to_numpy(float)).all()):
        raise ValueError('Invalid study mapping or risk scores')
    raw = scores.registry.where(study.eq(2), scores.shared)
    rank = raw.groupby(study).rank(method='average', pct=True)
    size = raw.groupby(study).transform('size')
    return rank.where(size > 1, .5).rename('prediction')


def submit(root, output='submission.csv'):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f'Use a clean output path for V62: {output}')
    with threadpool_limits(limits=1):
        p, x, _ = load_panel(root, 'train')
        q, z, _ = load_panel(root, 'test')
        sample = pd.read_csv(root / 'sample_submission.csv', dtype={ID: str})
        if (list(sample) != [ID, 'prediction'] or sample[ID].isna().any()
                or not sample[ID].is_unique or set(sample[ID]) != set(q.index)):
            raise ValueError('Sample submission and query IDs disagree')
        scores, info = predict(x, p[LABELS], z)
        result = route(scores, q.STUDYTYPE).loc[sample[ID]]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / 'v62.csv'
        result.to_csv(path, index_label=ID)
        saved = pd.read_csv(path, dtype={ID: str}, converters={'prediction': float})
        if (list(saved) != [ID, 'prediction'] or not saved[ID].equals(sample[ID])
                or not saved.prediction.between(0., 1.).all()
                or not np.array_equal(saved.prediction.to_numpy(), result.to_numpy())):
            raise ValueError('Invalid V62 CSV round trip')
        path.replace(output)
    print(f'V62 verified {len(result)} rows, {info["iterations"]} optimizer iterations', flush=True)
    return result

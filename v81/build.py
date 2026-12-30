"""Embed only the registry-trained model and V70 dependencies."""
import inspect
from pathlib import Path
from v71.build import read_anchor
from v78.build import insert_trial, write_trial
from .model import panel81, groups81, fit81, transform81, adjust81

OUT = Path("kaggle/v81")
TITLE = """# Novartis V81 | Matched registry comparisons

Retain V70 registry predictions. For trial patients, adjust the contribution
of five baseline variables using a ranking model fitted within therapy and
monitoring groups. No external patient data enter training or inference.
Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    prediction[rows] = original
    if study == "trial":
        source81 = panel81(train, tabs)
        target81 = panel81(patients, model.align(visits))
        labels81 = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            fitted81 = fit81(source81, labels81, groups81(train, tabs))
            prediction[rows] = adjust81(original, fitted81, target81)'''


def embedded():
    return "\n".join(map(inspect.getsource, (panel81, groups81, fit81, transform81, adjust81)))


def modify(original):
    return insert_trial(original, 81, embedded(), TRIAL)


def build():
    write_trial(modify(read_anchor()), 81, OUT, TITLE, "V81 adds within-group baseline comparisons")


if __name__ == "__main__":
    build()

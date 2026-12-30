"""Build an offline V82 notebook with the pinned V70 registry branch."""
import inspect
from pathlib import Path
from v71.build import read_anchor
from v77.model import clinical77
from v78.build import insert_trial, write_trial
from v78.model import graph78
from v79.diagnostic import supported
from v79.model import panel79, moments79
from .model import check82, prior82, fit82

OUT = Path("kaggle/v82")
TITLE = """# Novartis V82 | Clinical feature families

Train a pairwise ridge ranker with separate penalties for clinical
feature families. Keep V70 for the registry. Trial performance is
unknown because all training patients are from the registry.
Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    prediction[rows] = original
    if study == "trial":
        x82 = panel79(train, tabs)
        z82 = panel79(patients, model.align(visits))
        y82 = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            risk82 = fit82(x82, y82, z82)
        if np.ptp(risk82) > 1e-12:
            prediction[rows] = rank01(risk82)'''


def embedded():
    helpers = (clinical77, graph78, panel79, moments79, supported, check82, prior82, fit82)
    return "\n".join(map(inspect.getsource, helpers))


def modify(original):
    return insert_trial(original, 82, embedded(), TRIAL)


def build():
    write_trial(modify(read_anchor()), 82, OUT, TITLE, "V82 adds feature-family regularization")


if __name__ == "__main__":
    build()

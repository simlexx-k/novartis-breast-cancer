"""Embed V79 in the reviewed offline V70 notebook."""
import inspect
from pathlib import Path

from v71.build import read_anchor
from v77.model import clinical77
from v78.build import insert_trial, write_trial
from v78.model import graph78, scale78
from .model import panel79, moments79, blocks79, objective79, fit79, predict79

OUT = Path("kaggle/v79")
TITLE = """# Novartis V79 | Period-balanced pairwise ranking

Keep V70 registry ranks. Fit one trial ranking that penalizes poor
performance in any of three follow-up periods. Only registry patients
have training outcomes. Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    prediction[rows] = original
    if study == "trial":
        source = panel79(train, tabs)
        target = panel79(patients, model.align(visits))
        labels = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            risk79 = predict79(source, labels, target)[0]
        if np.ptp(risk79) > 1e-12:
            prediction[rows] = rank01(risk79)'''


def embedded():
    helpers = (clinical77, scale78, graph78, panel79, moments79, blocks79, objective79, fit79, predict79)
    return "from scipy.special import logsumexp, softmax\n\n" + "\n".join(map(inspect.getsource, helpers))


def modify(original):
    return insert_trial(original, 79, embedded(), TRIAL)


def build():
    write_trial(modify(read_anchor()), 79, OUT, TITLE, "V79 adds a period-balanced pairwise ranker")


if __name__ == "__main__":
    build()

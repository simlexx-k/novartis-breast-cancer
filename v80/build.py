"""Package the V80 correction with V70 registry ranks and its offline inputs."""
import inspect
from pathlib import Path

from v71.build import read_anchor
from v77.model import clinical77
from v78.build import insert_trial, write_trial
from v78.model import graph78
from v79.diagnostic import supported
from v79.model import panel79, moments79
from .model import dates80, timing80, history80, panel80, fit80, adjust80

OUT = Path("kaggle/v80")
TITLE = """# Novartis V80 | Timing across treatment histories

Keep V70 registry ranks. Adjust trial ranks using the difference between
two registry models fitted with and without timing across medication,
radiotherapy and surgery records. Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    prediction[rows] = original
    if study == "trial":
        source = panel80(train, tabs)
        target = panel80(patients, model.align(visits))
        labels = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            _, prior80, joint80, sigma80 = fit80(source, labels, target)
            prediction[rows] = adjust80(original, prior80, joint80, sigma80)'''


def embedded():
    helpers = (clinical77, panel79, graph78, moments79, supported, dates80, timing80,
               history80, panel80, fit80, adjust80)
    return "\n".join(map(inspect.getsource, helpers))


def modify(original):
    return insert_trial(original, 80, embedded(), TRIAL)


def build():
    write_trial(modify(read_anchor()), 80, OUT, TITLE, "V80 adds cross-table treatment timing")


if __name__ == "__main__":
    build()

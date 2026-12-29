"""Build an offline V74 notebook from the pinned original V70 scorer."""
import hashlib
import json
from pathlib import Path

import nbformat

from v71.build import INPUTS, MARKER, OLD, OUT as TEMPLATE, PIN, extract, read_anchor

OUT = Path("kaggle/v74")
TITLE = """# Novartis V74 | Trial ranking under changes in data collection

Keep the V70 registry ranks. Blend V70 trial ranks equally with a survival
model chosen by three-fold validation on registry patients. The new model
omits questionnaire values and trains with missing visit measurements.
All labeled examples are registry patients. Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    trial_risk = None
    if study == "trial":
        source, groups = panel(train, tabs, recency_table, landmark_table)
        target, _ = panel(patients, model.align(visits), recency_table, landmark_table)
        labels = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            heads, choice = predict(source, labels, groups, target)
        trial_risk = heads[choice][0]
    prediction[rows] = combine(original, trial_risk, study)
    if study == "registry":
        np.testing.assert_array_equal(prediction[rows], original)'''


def modify(original):
    if (hashlib.sha256(original.encode()).hexdigest() != PIN
            or original.count(MARKER) != 1 or original.count(OLD) != 1):
        raise ValueError("Unreviewed V70 scorer")
    extra = Path(__file__).with_name("model.py").read_text()
    code = original.replace(MARKER, "# V74 trial model\n" + extra + "\n" + MARKER)
    code = code.replace(OLD, TRIAL)
    compile(code, "V74 scorer", "exec")
    return code


def build():
    code = modify(read_anchor())
    # Keep the V71 validation harness, license and attribution. Replace its scorer entirely.
    book = nbformat.read(TEMPLATE / "novartis_v71.ipynb", as_version=4)
    book.cells[0].source = TITLE
    book.cells[1].source = ("# Adapted from Roman M's Day 99 V19 via Simon Kosgei's V70.\n"
                            "# V74 changes the trial output only. See credits below.\n"
                            "scored_script = r'''" + code + "'''")
    book.cells[2].source = book.cells[2].source.replace("V71", "V74").replace("verify_v71", "verify_v74")
    book.cells[3].source = book.cells[3].source.replace(
        "V71 adds a registry rank correction", "V74 adds a trial survival model")
    for idx, cell in enumerate(book.cells):
        cell.id = f"v74-{idx}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            cell.outputs = []
            cell.execution_count = None
    if extract(book.cells[1].source) != code:
        raise ValueError("Embedded code mismatch")
    nbformat.validate(book)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "novartis_v74.ipynb"
    nbformat.write(book, OUT / filename)
    metadata = dict(id="simonkosgei/novartis-v74", title="Novartis V74", code_file=filename,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=False, enable_internet=False, **INPUTS)
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUT / filename, hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build()

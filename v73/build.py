"""Build an offline V73 notebook from the pinned original V70 scorer."""
import hashlib
import json
from pathlib import Path

import nbformat

from v71.build import INPUTS, MARKER, OLD, OUT as TEMPLATE, PIN, extract, read_anchor

OUT = Path("kaggle/v73")
TITLE = """# Novartis V73 | Time-varying trial ranker

Keep the V70 registry predictions. For the trial only, combine three parts
V70 rank with one part neural survival rank. Fit the network on registry
patients using pooled and stratified risk sets with three follow-up periods.
All validation uses registry patients as proxies. No labeled trial examples
are available. Research use only. No clinical validation.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    trial_risk = None
    if study == "trial":
        source, groups = panel(train, tabs, recency_table, landmark_table)
        target, _ = panel(patients, model.align(visits), recency_table, landmark_table)
        labels = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        trial_risk = predict(source, labels, groups, target)[0]
    prediction[rows] = combine(original, trial_risk, study)
    if study == "registry":
        np.testing.assert_array_equal(prediction[rows], original)'''


def modify(original):
    if (hashlib.sha256(original.encode()).hexdigest() != PIN
            or original.count(MARKER) != 1 or original.count(OLD) != 1):
        raise ValueError("Unreviewed V70 scorer")
    extra = Path(__file__).with_name("model.py").read_text()
    code = original.replace(MARKER, "# V73 trial model\n" + extra + "\n" + MARKER)
    code = code.replace(OLD, TRIAL)
    compile(code, "V73 scorer", "exec")
    return code


def build():
    code = modify(read_anchor())
    # Keep the V71 validation harness, license and attribution. Replace its scorer entirely.
    book = nbformat.read(TEMPLATE / "novartis_v71.ipynb", as_version=4)
    book.cells[0].source = TITLE
    book.cells[1].source = ("# Adapted from Roman M's Day 99 V19 via Simon Kosgei's V70.\n"
                            "# V73 changes the trial output only. See credits below.\n"
                            "scored_script = r'''" + code + "'''")
    book.cells[2].source = book.cells[2].source.replace("V71", "V73").replace("verify_v71", "verify_v73")
    book.cells[3].source = book.cells[3].source.replace(
        "V71 adds a registry rank correction", "V73 adds a neural trial model")
    for idx, cell in enumerate(book.cells):
        cell.id = f"v73-{idx}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            cell.outputs = []
            cell.execution_count = None
    if extract(book.cells[1].source) != code:
        raise ValueError("Embedded code mismatch")
    nbformat.validate(book)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "novartis_v73.ipynb"
    nbformat.write(book, OUT / filename)
    metadata = dict(id="simonkosgei/novartis-v73", title="Novartis V73", code_file=filename,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=False, enable_internet=False, **INPUTS)
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUT / filename, hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build()

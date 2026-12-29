"""Build the offline research notebook with the original registry branch."""
import hashlib
import json
from pathlib import Path

import nbformat

from v71.build import INPUTS, MARKER, OLD, OUT as TEMPLATE, PIN, extract, read_anchor

OUT = Path("kaggle/v78")
TITLE = """# Novartis V78 | Transferring progression order

Keep the V70 registry model. For each pair of trial patients, estimate
their relative risk by comparing their soft matches in the registry.
All labeled observations are registry patients. Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    prediction[rows] = original
    if study == "trial":
        source, _ = panel(train, tabs, recency_table, landmark_table)
        target, _ = panel(patients, model.align(visits), recency_table, landmark_table)
        labels = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            risk78 = predict78(source, labels, target)[0]
        if np.ptp(risk78) > 1e-12:
            prediction[rows] = rank01(risk78)'''


def embedded():
    prep = (Path(__file__).parents[1] / "v74/model.py").read_text().split("def matrices(")[0]
    local = Path(__file__).with_name("model.py").read_text()
    return prep + local.replace("from v74.model import FEATURES", "")


def modify(original):
    if (hashlib.sha256(original.encode()).hexdigest() != PIN
            or original.count(MARKER) != 1 or original.count(OLD) != 1):
        raise ValueError("Unreviewed V70 scorer")
    code = original.replace(MARKER, "# V78 trial model\n" + embedded() + "\n" + MARKER)
    code = code.replace(OLD, TRIAL)
    compile(code, "V78 scorer", "exec")
    return code


def build():
    code = modify(read_anchor())
    book = nbformat.read(TEMPLATE / "novartis_v71.ipynb", as_version=4)
    book.cells[0].source = TITLE
    book.cells[1].source = ("# Adapted from Roman M's Day 99 V19 via Simon Kosgei's V70.\n"
                            "# V78 changes only the trial output. See credits below.\n"
                            "scored_script = r'''" + code + "'''")
    book.cells[2].source = book.cells[2].source.replace("V71", "V78").replace("verify_v71", "verify_v78")
    book.cells[3].source = book.cells[3].source.replace(
        "V71 adds a registry rank correction", "V78 adds a trial pair transfer model")
    for idx, cell in enumerate(book.cells):
        cell.id = f"v78-{idx}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            cell.outputs = []
            cell.execution_count = None
    if extract(book.cells[1].source) != code:
        raise ValueError("Embedded code mismatch")
    nbformat.validate(book)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "novartis_v78.ipynb"
    nbformat.write(book, OUT / filename)
    metadata = dict(id="simonkosgei/novartis-v78", title="Novartis V78", code_file=filename,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=False, enable_internet=False, **INPUTS)
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUT / filename, hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build()

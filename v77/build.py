"""Build an offline V77 notebook from the pinned original V70 scorer."""
import hashlib
import json
from pathlib import Path

import nbformat

from v71.build import INPUTS, MARKER, OLD, OUT as TEMPLATE, PIN, extract, read_anchor

OUT = Path("kaggle/v77")
TITLE = """# Novartis V77 | Nested trial ensemble

Keep the V70 registry ranks. For the trial, leave half the weight on V70.
Learn the remaining weights from inner-fold pair errors of the polynomial
kernel, first-year Cox model and 52-feature ranker. All training patients
come from the registry. Research use only.
"""
TRIAL = '''    original = day99_final(stages, z, study)
    if study == "trial":
        aligned = model.align(visits)
        source, groups = panel(train, tabs, recency_table, landmark_table)
        target, _ = panel(patients, aligned, recency_table, landmark_table)
        source = source.join(clinical77(train, tabs))
        target = target.join(clinical77(patients, aligned))
        labels = train.set_index(ID)[["PROGRESSDAY", "PROGRESS"]]
        with threadpool_limits(limits=1):
            ranks, weights, _ = stack77(source, labels, groups, target)
        prediction[rows] = blend77(original, ranks, weights)
    else:
        prediction[rows] = original
        np.testing.assert_array_equal(prediction[rows], original)'''


def embedded():
    import inspect
    from probit_tuning import polynomial_kernel, fit_kernel_arrays
    from v75.model import cox_fit
    from v76.model import survival_indices, survival_loss

    root = Path(__file__).parents[1]
    prep = (root / "v74/model.py").read_text().split("def risk_groups(")[0]
    local = Path(__file__).with_name("model.py").read_text()
    imports = """from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from torch.nn import functional as F
"""
    helpers = [polynomial_kernel, fit_kernel_arrays, cox_fit, survival_indices, survival_loss]
    return "\n".join([prep, imports, *(inspect.getsource(fn) for fn in helpers),
                      local[local.index("HEADS77 ="):]])


def modify(original):
    if (hashlib.sha256(original.encode()).hexdigest() != PIN
            or original.count(MARKER) != 1 or original.count(OLD) != 1):
        raise ValueError("Unreviewed V70 scorer")
    extra = embedded()
    code = original.replace(MARKER, "# V77 trial model\n" + extra + "\n" + MARKER)
    code = code.replace(OLD, TRIAL)
    compile(code, "V77 scorer", "exec")
    return code


def build():
    code = modify(read_anchor())
    # Keep the V71 validation harness, license and attribution. Replace its scorer entirely.
    book = nbformat.read(TEMPLATE / "novartis_v71.ipynb", as_version=4)
    book.cells[0].source = TITLE
    book.cells[1].source = ("# Adapted from Roman M's Day 99 V19 via Simon Kosgei's V70.\n"
                            "# V77 changes the trial output only. See credits below.\n"
                            "scored_script = r'''" + code + "'''")
    book.cells[2].source = book.cells[2].source.replace("V71", "V77").replace("verify_v71", "verify_v77")
    book.cells[3].source = book.cells[3].source.replace(
        "V71 adds a registry rank correction", "V77 adds a nested trial ensemble")
    for idx, cell in enumerate(book.cells):
        cell.id = f"v77-{idx}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            cell.outputs = []
            cell.execution_count = None
    if extract(book.cells[1].source) != code:
        raise ValueError("Embedded code mismatch")
    nbformat.validate(book)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "novartis_v77.ipynb"
    nbformat.write(book, OUT / filename)
    metadata = dict(id="simonkosgei/novartis-v77", title="Novartis V77", code_file=filename,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=False, enable_internet=False, **INPUTS)
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUT / filename, hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build()

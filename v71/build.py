"""Build the private offline notebook from the pinned Kaggle V70 scorer."""
import ast
import hashlib
import json
from pathlib import Path

import nbformat
import pandas as pd

ANCHOR = Path("artifacts/v71/anchor/novartis-v70.ipynb")
OUT = Path("kaggle/v71")
PIN = "f7f45b707b4bf2d4514b15fa14804054ac9bdb51408113da5bc4cc5459c18ae0"
MARKER = "torch.set_num_threads(os.cpu_count() or 4)\nmodel = StackedBlend()"
OLD = "    prediction[rows] = day99_final(stages, z, study)"
NEW = """    original = day99_final(stages, z, study)
    prediction[rows] = v71_rank(original, votes, study)
    if study == "trial":
        np.testing.assert_array_equal(prediction[rows], original)"""
TITLE = """# Novartis V71 | Registry rank correction

Fit the V70 ensemble with both offline PFN inputs. Retain the trial predictions.
For the registry, combine the compact survival and masked-view ranks. Move toward
their consensus while changing at most 8% of all within-registry pair orderings.
No outcomes enter that adjustment. The local benchmark is registry-only.

Research notebook for the Novartis competition. No clinical validation.
"""
INPUTS = {
    "competition_sources": ["novartis-breastcancer"],
    "dataset_sources": ["leoprovorov/survivalpfn-v01-offline", "prvsiyan/tabpfn-offline-wheels"],
    "model_sources": ["prior-labsai/tabpfn-v2-models/Other/default/1"],
    "kernel_sources": [],
}
VERIFY = '''
import hashlib
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

work = Path("/kaggle/working")
matches = [p.parent for p in Path("/kaggle/input").rglob("sample_submission.csv")
           if p.parent.name == "novartis-breastcancer" and (p.parent / "train.csv").is_file()]
if len(matches) != 1:
    raise ValueError("Attach exactly one Novartis competition input")
root = matches[0]
target = work / "submission.csv"
before = target.stat().st_mtime_ns if target.exists() else None
print("V71 scorer", hashlib.sha256(scored_script.encode()).hexdigest(), flush=True)
subprocess.run([sys.executable, "-u", "-"], cwd=work, input=scored_script, text=True, check=True)
if target.stat().st_mtime_ns == before:
    raise ValueError("Submission file not refreshed")
sample = pd.read_csv(root / "sample_submission.csv", dtype={"USUBJID": str})
test = pd.read_csv(root / "test.csv", dtype={"USUBJID": str})
saved = pd.read_csv(target, dtype={"USUBJID": str})
verify_v71(sample, test, saved)
print("V71 submission validated", flush=True)
'''


def verify_v71(sample, test, saved):
    for frame in (sample, test, saved):
        if frame.empty or frame.USUBJID.isna().any() or not frame.USUBJID.is_unique:
            raise ValueError("Missing or duplicate identifiers")
    if (list(saved) != ["USUBJID", "prediction"] or list(saved) != list(sample)
            or not saved.USUBJID.equals(sample.USUBJID)
            or set(saved.USUBJID) != set(test.USUBJID)
            or not test.STUDYTYPE.isin([1, 2]).all()):
        raise ValueError("Submission schema or cohort mismatch")
    if (not pd.api.types.is_numeric_dtype(saved.prediction)
            or pd.api.types.is_bool_dtype(saved.prediction)
            or not saved.prediction.between(0, 1).all()):
        raise ValueError("Invalid predictions")
    scores = saved.set_index("USUBJID").prediction
    for _, group in test.groupby("STUDYTYPE"):
        if len(group) > 1 and scores.loc[group.USUBJID].nunique() < 2:
            raise ValueError("Constant predictions within study")


def extract(cell):
    values = [ast.literal_eval(node.value) for node in ast.parse(cell).body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id == "scored_script"]
    if len(values) != 1:
        raise ValueError("Missing or duplicate scorer")
    return values[0]


def modify(original):
    if (hashlib.sha256(original.encode()).hexdigest() != PIN
            or original.count(MARKER) != 1 or original.count(OLD) != 1):
        raise ValueError("Unreviewed V70 scorer")
    extra = Path(__file__).with_name("ranking.py").read_text()
    code = original.replace(MARKER, "# V71 registry correction\n" + extra + "\n" + MARKER)
    code = code.replace(OLD, NEW)
    compile(code, "v71.py", "exec")
    return code


def read_anchor():
    """Allow a clean clone to rebuild without access to the private kernel."""
    if ANCHOR.is_file():
        raw = json.loads(ANCHOR.read_text())
        return extract("".join(raw["cells"][2]["source"]))
    book = nbformat.read(OUT / "novartis_v71.ipynb", as_version=4)
    code = extract(book.cells[1].source)
    start = code.index("# V71 registry correction\n")
    return (code[:start] + code[code.index(MARKER, start):]).replace(NEW, OLD)


def build():
    import inspect
    original = read_anchor()
    code = modify(original)
    if "'''" in code:
        raise ValueError("Cannot embed scorer with triple quotes")
    cells = [
        nbformat.v4.new_markdown_cell(TITLE),
        nbformat.v4.new_code_cell("# Adapted from Roman M's Day 99 V19 via Simon Kosgei's V70.\n"
                                  "# V71 changes the registry output only. See credits below.\n"
                                  "scored_script = r'''" + code + "'''"),
        nbformat.v4.new_code_cell(inspect.getsource(verify_v71) + "\n" + VERIFY.strip()),
        nbformat.v4.new_markdown_cell(
            "## Credits\n\nBased on [Roman M, Day 99 V19](https://www.kaggle.com/code/helloromiro/"
            "day-99-ranking-breast-cancer-progression?scriptVersionId=389384867) "
            "and the contributors credited in the scorer, via "
            "[Novartis V70](https://www.kaggle.com/code/simonkosgei/novartis-v70). "
            "V71 adds a registry rank correction and output checks. "
            "The attached models and wheels retain their separate licenses.\n\n"
            "<details><summary>Apache License 2.0 for the upstream scorer</summary>\n\n"
            "```text\n" + Path(__file__).with_name("Apache-2.0.txt").read_text().strip()
            + "\n```\n</details>"),
    ]
    for idx, cell in enumerate(cells):
        cell.id = "v71-" + str(idx)
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nbformat.validate(notebook)
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "novartis_v71.ipynb"
    nbformat.write(notebook, OUT / filename)
    metadata = dict(id="simonkosgei/novartis-v71", title="Novartis V71", code_file=filename,
                    language="python", kernel_type="notebook", is_private=True, enable_gpu=False,
                    enable_internet=False, **INPUTS)
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUT / filename, hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    build()

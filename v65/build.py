"""Keep the fitted student and private Kaggle bundle under ignored artifacts."""
import inspect
import json
from pathlib import Path

from .student import transform, score
from .train import MODEL

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/"artifacts/kaggle/v65"
BOOK = "novartis_v65.ipynb"
META = "kernel-metadata.json"


def notebook(model):
    title = """# Novartis V65 | Distilled survival ranking

This CPU notebook uses a frozen student trained on the competition registry.
Training combined comparable-pair outcomes with cross-fitted V20 risk scores
and close-pair ordering. Inference requires only NumPy, pandas, the Python
standard library and competition test data. Predictions are within-study
percentile ranks, with higher ranks indicating earlier progression.
"""
    cells = [dict(cell_type="markdown", id="overview", metadata={}, source=title.splitlines(True))]
    inference = "".join(line for line in (ROOT/"v65/inference.py").read_text().splitlines(True)
                        if not line.startswith(("from .", "from v63.")))
    for name, code in (
        ("panel", (ROOT/"v63/panel.py").read_text()),
        ("student", inspect.getsource(transform)+"\n"+inspect.getsource(score)),
        ("inference", inference),
        ("parameters", "model = "+repr(model)+"\n"),
        ("run", "predictions = submit(model, find_root())\n"),
    ):
        compile(code, name, "exec")
        cells.append(dict(cell_type="code", id=name, metadata={}, execution_count=None,
                          outputs=[], source=code.splitlines(True)))
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        language_info=dict(name="python")))


def package():
    return {BOOK: notebook(json.loads((ROOT/MODEL).read_text())), META: dict(
        id="simonkosgei/novartis-v65", title="Novartis V65", code_file=BOOK,
        language="python", kernel_type="notebook", is_private="true",
        enable_gpu="false", enable_internet="false", competition_sources=["novartis-breastcancer"],
        dataset_sources=[], kernel_sources=[], model_sources=[])}


def verify():
    expected = package()
    if {p.name for p in DEST.iterdir()} != set(expected):
        raise ValueError("Unexpected upload folder contents")
    for name, value in expected.items():
        path = DEST/name
        if path.is_symlink() or json.loads(path.read_text()) != value:
            raise ValueError(f"Stale upload file {name}")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name, value in package().items():
        (DEST/name).write_text(json.dumps(value, indent=1)+"\n")
    verify()
    print(DEST)

"""Package the exact evaluation recipe into a standalone CPU notebook."""
import json
from pathlib import Path

from v63.inference import CLIN_BASE, GATE_NO_QS

ROOT = Path(__file__).resolve().parents[1]
UPLOAD = ROOT/"kaggle"/"v64"
BOOK = "novartis_v64.ipynb"
META = "kernel-metadata.json"


def notebook():
    title = """# Novartis V64 | Distributional survival

This offline CPU notebook fits day-99 survival models using the competition data.
It averages within-study ranks from a two-component location-scale mixture and
symmetric trees with time-varying hazard effects. Each arm scores patients using
the training Kaplan–Meier event distribution. The model excludes questionnaire
features and learns its ridge penalties using inner training folds.
"""
    cells = [dict(cell_type="markdown", id="overview", metadata={}, source=title.splitlines(True))]
    for name in ("panel", "aft", "trees", "model", "inference", "run"):
        if name == "run":
            code = "predictions = submit(find_root())\n"
        else:
            path = ROOT/("v63" if name == "panel" else "v64")/f"{name}.py"
            code = "".join(line for line in path.read_text().splitlines(True)
                           if not line.startswith(("from .", "from v63.")))
            if name == "panel":
                code += f"\nCLIN_BASE = {CLIN_BASE!r}\nGATE_NO_QS = {GATE_NO_QS!r}\n"
        compile(code, name, "exec")
        cells.append(dict(cell_type="code", id=name, metadata={}, execution_count=None,
                          outputs=[], source=code.splitlines(True)))
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        language_info=dict(name="python")))


def package():
    return {BOOK: notebook(), META: dict(
        id="simonkosgei/novartis-v64", title="Novartis V64", code_file=BOOK,
        language="python", kernel_type="notebook", is_private="true",
        enable_gpu="false", enable_internet="false", competition_sources=["novartis-breastcancer"],
        dataset_sources=[], kernel_sources=[], model_sources=[])}


def verify():
    expected = package()
    if {p.name for p in UPLOAD.iterdir()} != set(expected):
        raise ValueError("Unexpected file in upload folder")
    for name, value in expected.items():
        path = UPLOAD/name
        if path.is_symlink() or json.loads(path.read_text()) != value:
            raise ValueError(f"Stale upload file {name}")


if __name__ == "__main__":
    UPLOAD.mkdir(parents=True, exist_ok=True)
    for name, data in package().items():
        (UPLOAD/name).write_text(json.dumps(data, indent=1)+"\n")
    verify()
    print(UPLOAD)

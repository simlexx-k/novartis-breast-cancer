"""Build a self-contained Kaggle kernel from verified local source and two weights."""
import ast
import json
from pathlib import Path

from peak_reference import probit_source
from v17_compare import DEST, GRID

LOCAL = {"features","probit","v14","v15","v15_report","v16","nested_transfer"}


def inline(name, stop=None):
    source = Path(name+".py").read_text()
    if stop:
        source = source[:source.index("def "+stop+"(")]
    lines = source.splitlines()
    for n in ast.parse(source).body:
        if isinstance(n,ast.ImportFrom) and n.module in LOCAL:
            lines[n.lineno-1:n.end_lineno] = [""]*(n.end_lineno-n.lineno+1)
    return "\n".join(lines).strip()


def notebook(weights=None, source=None):
    local = weights is None and source is None
    if not local and (not source or not weights or set(weights)!={"trial","registry"}
                      or any(w not in GRID for w in weights.values())):
        raise ValueError("Unexpected V17 weights")
    cells = []

    def add(text, kind="code"):
        cell = dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind == "code":
            compile(text,"v17_cell","exec")
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)

    if local:
        add("""## Local research notebook
Run from the V17 repository root with V16 predictions and the pinned V13 source.
Use `make v17` to generate the standalone Kaggle version. This local notebook
executes the same comparison and writes submission.csv in the working directory.""","markdown")
        add("from peak_reference import probit_source\nfrom v17_compare import compare\nweights = compare()")
    model_source = "probit_source()" if local else repr(source)
    add("""# Novartis • Day 99 treatment trajectories
Rank each study separately. Registry scores combine treatment history and clinical
interactions. Trial scores combine Probit and a treatment correction selected on
training folds. Only registry outcomes are available for fitting.

The clinical features and six Probit estimators are extracted from
[SpeedSci V13, version 1](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584)
under Apache 2.0. The original runner is replaced with nested ranking and
study-specific inference. Research use only.""","markdown")
    add("""from pathlib import Path
from types import ModuleType
roots = [Path("/kaggle/input/competitions/novartis-breastcancer"),
         Path("/kaggle/input/novartis-breastcancer"), Path("data/raw")]
root = next(p for p in roots if (p/"train.csv").is_file())
module = ModuleType("peak_probit")
exec(""" + model_source + """,module.__dict__)
module.torch.set_num_threads(1)
original_cat = module.CatBoostRegressor
def single_cat(**kwargs):
    kwargs["thread_count"] = 1
    return original_cat(**kwargs)
module.CatBoostRegressor = single_cat""")
    add(inline("features","baseline_features"))
    add(inline("probit","blend_probit"))
    add(inline("v14","challenge"))
    add('DOMAINS = ("monitored","surveys","therapy2")\n'+
        inline("v15_report","groups").replace("models=MODELS","models"))
    add(inline("v16","diagnostics"))
    add(inline("v17"))
    if local:
        add('submit(root,module,weights["registry"],weights["trial"],"submission.csv")')
    else:
        add(f'submit(root,module,{weights["registry"]!r},{weights["trial"]!r},"submission.csv")')
    add("## Apache 2.0 license\n\n"+Path("/usr/share/common-licenses/Apache-2.0").read_text(),"markdown")
    return dict(nbformat=4,nbformat_minor=4,cells=cells,
                metadata={"kernelspec":{"name":"python3","language":"python","display_name":"Python 3"}})


def execute(book, folder):
    import os
    here = Path.cwd()
    namespace = {"__name__":"__main__"}
    try:
        os.chdir(folder)
        for cell in book["cells"]:
            if cell["cell_type"]=="code":
                exec("".join(cell["source"]),namespace)
    finally:
        os.chdir(here)


if __name__ == "__main__":
    import tempfile
    import pandas as pd
    book = notebook(json.loads((DEST/"weights.json").read_text()),probit_source())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/"data").symlink_to(Path("data").resolve(),target_is_directory=True)
        execute(book,folder)
        sample = pd.read_csv("data/raw/sample_submission.csv",dtype={"USUBJID":str})
        result = pd.read_csv(folder/"submission.csv",dtype={"USUBJID":str})
        if (not sample.USUBJID.equals(result.USUBJID) or list(result)!=list(sample)
                or not result.prediction.between(0,1).all()):
            raise ValueError("Notebook submission validation failed")
    path = DEST/"novartis_v17.ipynb"
    path.write_text(json.dumps(book,ensure_ascii=False,indent=1))
    print("Notebook checked:",path)

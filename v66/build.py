"""Build and optionally execute the private standalone notebook."""
import argparse
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/"kaggle/v66"
BOOK = "novartis_v66.ipynb"
META = "kernel-metadata.json"


def notebook():
    text = """# Novartis V66 | Masked multi-view survival ranking

Training hides blocks of clinical records and learns to reconstruct them
without outcomes. One task forecasts day 29–99 measurements from the
remaining blocks. A kernel ranker and a censoring-weighted tree ensemble
then learn progression risk from raw features and the frozen representation.
Only the competition data are needed. Ranks are computed within each study.
"""
    cells = [dict(cell_type="markdown",id="overview",metadata={},source=text.splitlines(True))]
    for name in ("base","panel","encoder","model","inference","run"):
        if name=="run":
            code = "predictions = submit(find_root())\n"
        else:
            path = ROOT/("v63/panel.py" if name=="base" else f"v66/{name}.py")
            code = "".join(line for line in path.read_text().splitlines(True)
                           if not line.startswith(("from .","from v63.")))
        compile(code,name,"exec")
        cells.append(dict(cell_type="code",id=name,metadata={},execution_count=None,
                          outputs=[],source=code.splitlines(True)))
    return dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(
        kernelspec=dict(name="python3",display_name="Python 3",language="python"),
        language_info=dict(name="python")))


def package():
    return {BOOK:notebook(),META:dict(
        id="simonkosgei/novartis-v66",title="Novartis V66",code_file=BOOK,
        language="python",kernel_type="notebook",is_private="true",
        enable_gpu="false",enable_internet="false",competition_sources=["novartis-breastcancer"],
        dataset_sources=[],kernel_sources=[],model_sources=[])}


def verify():
    expected = package()
    if {p.name for p in DEST.iterdir()} != set(expected):
        raise ValueError("Unexpected upload folder contents")
    for name,data in expected.items():
        path = DEST/name
        if path.is_symlink() or json.loads(path.read_text()) != data:
            raise ValueError(f"Stale upload file {name}")


def preview():
    from .inference import submit
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/"data").symlink_to(ROOT/"data",target_is_directory=True)
        try:
            os.chdir(work)
            env = {}
            for cell in json.loads((DEST/BOOK).read_text())["cells"][1:]:
                exec(compile("".join(cell["source"]),cell["id"],"exec"),env)
            submit(ROOT/"data/raw","module.csv")
            if Path("module.csv").read_bytes() != Path("submission.csv").read_bytes():
                raise ValueError("Notebook prediction mismatch")
        finally:
            os.chdir(original)
    print("Identical notebook and module CSVs")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    for name,data in package().items():
        (DEST/name).write_text(json.dumps(data,indent=1)+"\n")
    verify()
    if args.preview:
        preview()

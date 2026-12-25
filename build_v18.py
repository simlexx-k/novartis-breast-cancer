"""Build study isolation and pinned complete reference as separate Kaggle notebooks."""
import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from peak_reference import SOURCE, SOURCE_SHA, fingerprint, parse_reference, probit_source
from v17_notebook import execute, inline

DEST = Path("artifacts/v18")
ROOTS = """from pathlib import Path
root = next(p for p in (Path('/kaggle/input/competitions/novartis-breastcancer'),
                        Path('/kaggle/input/novartis-breastcancer'), Path('data/raw'))
            if (p/'train.csv').is_file())
"""
PFN_CHECKPOINT = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
PFN_SOURCE = "7df56d21d84ce02fff3a50faf49a975b7ced19c440e8e3945f3a08bdc050f8dc"
CREDIT = """Reference: [SpeedSci V13, version 1](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584).
Competition research only."""


def assemble(title, parts):
    cells = []
    license_text = Path("/usr/share/common-licenses/Apache-2.0").read_text()
    for i,text in enumerate([title+"\n\n"+CREDIT,*parts,"## License\n\n"+license_text]):
        cell = dict(cell_type="markdown",source=text.splitlines(keepends=True),metadata={})
        if 0<i<=len(parts):
            compile(text,"cell","exec")
            cell.update(cell_type="code",outputs=[],execution_count=None)
        cells.append(cell)
    return dict(nbformat=4,nbformat_minor=4,cells=cells,
                metadata={"kernelspec":{"name":"python3","language":"python","display_name":"Python 3"}})


def book_a(source):
    return assemble("# V18A • Registry-only treatment adjustment\n"
                    "Extracted V13 Probit families. Trial predictions remain standalone Probit. "
                    "Registry combines Sequence and Interaction with equal weights.", [
        ROOTS+"from types import ModuleType\nmodule=ModuleType('peak_probit')\nexec("+repr(source)+",module.__dict__)",
        inline("features","baseline_features"),inline("probit"),inline("v14","challenge"),
        inline("v16","select"),inline("v17","submit"),inline("v18a").replace("from v17 import history_for, train_proxy, study_ranks, mix",""),
        'submit_a(root,module,"submission.csv")'])


def book_b(source, sha):
    return assemble("# V18B • Complete V13 reference\n"
                    "The reference scoring script is unchanged. The wrapper checks the inputs and output. "
                    "Attach the competition and [SurvivalPFN v0.1 offline, version 1]"
                    "(https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline/versions/1).", [
        ROOTS+Path(__file__).resolve().with_name("v18b_runner.py").read_text(),
        """folder = next((p for p in (Path('/kaggle/input/datasets/leoprovorov/survivalpfn-v01-offline'),
                            Path('/kaggle/input/survivalpfn-v01-offline'))
               if (p/'survivalpfn_v0.1.pt').is_file()), None)
if folder is None:
    raise FileNotFoundError('Attach SurvivalPFN v0.1 offline version 1')
""" + f"checkpoint = check_bundle(folder,{PFN_CHECKPOINT!r},{PFN_SOURCE!r})",
        f"run_reference({source!r},{sha!r},root,checkpoint)"])


def check_a(book, source, data=Path("data")):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/"data").symlink_to(data.resolve(),target_is_directory=True)
        execute(book,folder)
        control = assemble("Probit control",[ROOTS+"from types import ModuleType\n"
                           "module=ModuleType('peak_probit')\nexec("+repr(source)+",module.__dict__)\n"
                           "module.torch.set_num_threads(2)",inline("features","baseline_features"),
                           inline("probit"),'probit_submission(root,module,"control.csv")'])
        execute(control,folder)
        def read(path):
            return pd.read_csv(path,dtype={"USUBJID":str},converters={"prediction":float}).set_index("USUBJID")
        candidate = read(folder/"submission.csv")
        baseline = read(folder/"control.csv")
        study = read(folder/"data/raw/test.csv").STUDYTYPE
        trial = study.index[study.eq(1)]
        if not len(trial) or not study.eq(2).any():
            raise ValueError("Need both studies for isolation check")
        if not candidate.index.equals(baseline.index) or not candidate.loc[trial].equals(baseline.loc[trial]):
            raise ValueError("Trial control mismatch")
        print("Standalone trial predictions matched exactly.")


def build(mode):
    DEST.mkdir(parents=True,exist_ok=True)
    if mode=="a":
        source = probit_source()
        book = book_a(source)
        check_a(book,source)
    else:
        modules,weights = parse_reference()
        source = SOURCE.read_text(encoding="utf-8")
        compile(source,str(SOURCE),"exec")
        if (fingerprint(source)!=SOURCE_SHA or len(modules)!=9 or set(weights)!={"W_T1","W_T2"}
                or any(len(w)!=7 or abs(sum(w.values())-1)>1e-10 for w in weights.values())):
            raise ValueError("Unexpected reference architecture")
        book = book_b(source,SOURCE_SHA)
        manifest = dict(sha256=SOURCE_SHA,weights=weights,modules=sorted(modules),
                        checkpoint=PFN_CHECKPOINT,source=PFN_SOURCE)
        (DEST/"v18b_manifest.json").write_text(json.dumps(manifest,indent=2))
        print("Reference packaged. Full execution requires Kaggle and the pinned PFN attachment.")
    path = DEST/f"novartis_v18{mode}.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["a","b"])
    build(parser.parse_args().mode)

"""Build a local Kaggle notebook from a frozen V20 choice; no submission or fitting."""
import argparse
import hashlib
import json
from pathlib import Path

from .inference import checked_weights
from .search import REFERENCE_SHA, digest, reference_weights


def instrument(source):
    """Capture registry members at V13's output boundary, without changing predictions."""
    if hashlib.sha256(source.encode()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Unreviewed reference")
    marker = "    pred_map = pd.Series(pred, index=test[ID].values)"
    if source.count(marker) != 1:
        raise ValueError("Unexpected V13 prediction boundary")
    hook = """    if not len(idx2):
        pd.DataFrame(columns=[ID] + list(W_T2)).to_csv("v20_terms.csv", index=False)
    else:
        pd.DataFrame({ID: test[ID].values[idx2], **t2s}).to_csv("v20_terms.csv", index=False)
"""
    patched = source.replace(marker, hook+marker, 1)
    compile(patched, "reference.py", "exec")
    return patched


def code(book):
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"]=="code"]


def notebook(source, probit, weights, original_weights):
    from build_v18 import assemble, book_a, book_b
    w = checked_weights(weights)
    patched = instrument(source)
    parts = code(book_b(patched, hashlib.sha256(patched.encode()).hexdigest()))
    parts.insert(0, """from pathlib import Path
if Path("submission.csv").exists() or Path("v20_terms.csv").exists():
    raise FileExistsError("Start V20 in a clean working directory")
""")
    # V18A inlines older code (including v17.route). Keep V20's helpers
    # in their own global namespace, not the shared notebook cell namespace.
    runtime = Path(__file__).with_name("inference.py").read_text()
    parts.append("from types import ModuleType as V20ModuleType\n"
                 "v20_runtime = V20ModuleType('v20_runtime')\n"
                 f"exec(compile({runtime!r}, 'v20_runtime.py', 'exec'), v20_runtime.__dict__)\n"
                 "v20_id = v20_runtime.ID\n"
                 "import pandas as pd\nimport numpy as np\n" + f"""
v20_weights = {w!r}
v20_original_weights = {original_weights!r}
v20_reference = pd.read_csv("submission.csv", dtype={{v20_id:str}}, converters={{"prediction":float}}).set_index(v20_id).prediction
Path("submission.csv").unlink()
v20_study = pd.read_csv(root/"test.csv",dtype={{v20_id:str}}).set_index(v20_id).STUDYTYPE
v20_terms = pd.read_csv("v20_terms.csv",dtype={{v20_id:str}},converters={{k:float for k in v20_original_weights}}).set_index(v20_id)
v20_reg = v20_study.index[v20_study.eq(2)]
if not v20_terms.index.is_unique or set(v20_terms.index)!=set(v20_reg) or set(v20_terms)!=set(v20_original_weights):
    raise ValueError("Unexpected registry term IDs or components")
v20_terms = v20_terms.loc[v20_reg]
v20_runtime.check_scores(v20_terms)
if len(v20_reg):
    total = sum(w*v20_terms[k].rank(pct=True).to_numpy() for k,w in v20_original_weights.items())
    rebuilt = pd.Series(total,index=v20_reg).rank(pct=True)
    if not np.allclose(rebuilt,v20_reference.loc[v20_reg],rtol=0,atol=1e-12):
        raise ValueError("V13 registry reconstruction mismatch")
v20_terms = v20_terms.add_prefix("only_")
""")
    if w.get("registry",0)>0:
        parts.extend(code(book_a(probit))[:-1])
        parts.append("""
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"registry.csv"
    submit_a(root,module,path)
    v20_a = pd.read_csv(path,dtype={v20_id:str},converters={"prediction":float}).set_index(v20_id).prediction
if not v20_a.index.is_unique or set(v20_a.index)!=set(v20_study.index):
    raise ValueError("Invalid V18A patient IDs")
v20_terms["registry"] = v20_a.loc[v20_reg]
""")
    parts.append("""
import tempfile
v20_result = v20_runtime.route(v20_reference,v20_terms,v20_study,v20_weights)
v20_sample = pd.read_csv(root/"sample_submission.csv",dtype={v20_id:str})
if list(v20_sample)!=[v20_id,"prediction"] or not v20_sample[v20_id].is_unique or set(v20_sample[v20_id])!=set(v20_result.index):
    raise ValueError("Unexpected submission template")
v20_result = v20_result.loc[v20_sample[v20_id]]
with tempfile.TemporaryDirectory(dir=".") as tmp:
    path = Path(tmp)/"blend.csv"
    v20_result.to_csv(path,index_label=v20_id,header=["prediction"])
    saved = pd.read_csv(path,dtype={v20_id:str},converters={"prediction":float}).set_index(v20_id).prediction
    trial = v20_study.index[v20_study.eq(1)]
    if not saved.equals(v20_result.rename("prediction")) or not saved.loc[trial].equals(v20_reference.loc[trial]):
        raise ValueError("Output or trial preservation check failed")
    path.replace("submission.csv")
Path("v20_terms.csv").unlink()
print("V20 registry ensemble; V18B trial preserved",v20_weights)
""")
    return assemble("# V20 • Focused registry rank ensemble\n"
                    "Exploratory V19-cache selection. Trial predictions preserved from V18B. "
                    "Attach competition data and pinned SurvivalPFN v0.1 offline version 1. "
                    "Reference scoring is unchanged except for a registry component capture hook.", parts)


def main():
    from peak_reference import probit_source, SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("artifacts/v20/full"))
    parser.add_argument("--oof",type=Path,default=Path("artifacts/v19/full/oof.csv"))
    parser.add_argument("--train",type=Path,default=Path("data/raw/train.csv"))
    parser.add_argument("--allow-unconfirmed",action="store_true")
    a = parser.parse_args()
    choice = json.loads((a.results/"choice.json").read_text())
    if (choice["reference_sha"]!=REFERENCE_SHA or choice["oof_sha256"]!=digest(a.oof)
            or choice["train_sha256"]!=digest(a.train)
            or choice["protocol"]!="exploratory_cached_oof_v20"):
        raise ValueError("Stale V20 choice; rerun evaluation")
    if not choice["promote"] and not a.allow_unconfirmed:
        raise ValueError("Candidate did not pass the exploratory gate; keep V18B or use --allow-unconfirmed for research")
    weights = checked_weights(choice["weights"])
    prior = reference_weights(SOURCE)
    book = notebook(SOURCE.read_text(),probit_source() if weights.get("registry") else "",weights,prior)
    path = a.results/"novartis_v20.ipynb"
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False))
    print(path,"built only; full Kaggle execution and submission are separate")


if __name__=="__main__":
    main()

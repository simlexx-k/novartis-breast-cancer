"""Inspect SpeedSci's public Kaggle script, version 1 (386179584).

Source: https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072
The script is fetched separately and kept under ignored artifacts/research.
Load selected models only after checking the complete script fingerprint.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import ModuleType

SOURCE = Path("artifacts/research/peak/novartis-bc-v13-peak-072.py")
SOURCE_SHA = "55f7080552a5456a5caa34f98965b12a639111120afe7265b9de464b0c41e5e1"
WIDE_SHA = "fbfd22a3b6ee82f4ab110aee21678e3abcc0fd5cde8ae47a6b42b221f0a542d0"


def fingerprint(source):
    return hashlib.sha256(source.encode()).hexdigest()


def reviewed_tree():
    source = SOURCE.read_text(encoding="utf-8")
    if fingerprint(source) != SOURCE_SHA:
        raise ValueError("Expected the reviewed V13 version 1 script")
    return ast.parse(source)


def parse_reference():
    tree = reviewed_tree()
    modules = next(ast.literal_eval(n.iter.func.value) for n in tree.body
                   if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
                   and isinstance(n.iter.func, ast.Attribute) and n.iter.func.attr == "items")
    weights = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
               and n.targets[0].id in {"W_T1", "W_T2"}}
    return modules, weights


def load_wide():
    modules, _ = parse_reference()
    source = modules["public_wide.py"]
    if fingerprint(source) != WIDE_SHA:
        raise ValueError("Unexpected wide model source")
    module = ModuleType("peak_wide")
    exec(compile(source, "public_wide.py", "exec"), module.__dict__)
    return module


def load_trio():
    modules, _ = parse_reference()
    module = ModuleType("peak_trio")
    exec(compile(modules["public_trio.py"], "public_trio.py", "exec"), module.__dict__)
    return module


def load_opponent_cox():
    """Isolate four functions from the pinned script without running its main program."""
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize

    def functions(tree, names, **context):
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        namespace = ModuleType("peak_cox")
        namespace.__dict__.update(np=np, pd=pd, minimize=minimize, **context)
        exec(compile(ast.Module(nodes, type_ignores=[]), str(SOURCE), "exec"), namespace.__dict__)
        return namespace

    modules, _ = parse_reference()
    prep = functions(ast.parse(modules["pub_models.py"]), {"prep_fit", "prep_apply"})
    return functions(reviewed_tree(), {"opponent_counts", "fit_pred_opp_cox"}, pm=prep).fit_pred_opp_cox


def embedded_scripts(path):
    """Report embedded scored_script literals without executing notebook cells."""
    for number, cell in enumerate(json.loads(path.read_text())["cells"], 1):
        code = "".join(cell["source"])
        if cell["cell_type"] != "code" or "scored_script" not in code:
            continue
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "scored_script" for t in node.targets
            ):
                yield number, fingerprint(ast.literal_eval(node.value))


if __name__ == "__main__":
    modules, weights = parse_reference()
    print(SOURCE, SOURCE_SHA, len(modules), "embedded modules")
    print(json.dumps(weights, indent=2))
    for path in sorted(SOURCE.parent.parent.glob("*.ipynb")):
        for number, digest in embedded_scripts(path):
            print(path.name, "cell", number, "matches V13" if digest == SOURCE_SHA else digest)


def probit_source():
    """Isolate V13's Clinical v3 features and six fitted families, excluding its runner."""
    source = parse_reference()[0]["v1_exact.py"]
    names = {"_long_summary", "_recency", "build_features_v3", "select_usable_c3",
             "rank01", "probit_rank", "make_folds", "prep_fit", "prep_apply", "Poly2KernelPairwise",
             "SplinePairwise", "PairwiseElasticNet", "CoxRidge", "MultiScaleCatAFT"}
    lines = source.splitlines(keepends=True)
    chunks = ["""from __future__ import annotations
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.preprocessing import SplineTransformer
from catboost import CatBoostRegressor
import torch
import torch.nn.functional as F
DEVICE = torch.device("cpu")
"""]
    for node in ast.parse(source).body:
        if ((isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
                or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "COMPACT_V3_LIST")):
            chunks.append("".join(lines[node.lineno-1:node.end_lineno]))
    if len(chunks) != len(names) + 2:
        raise ValueError("Incomplete V13 Probit source")
    return "\n".join(chunks)


def load_probit():
    module = ModuleType("peak_probit")
    exec(compile(probit_source(), "peak_probit.py", "exec"), module.__dict__)
    return module

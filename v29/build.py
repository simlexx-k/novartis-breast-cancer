"""Build the fixed V29 hazard overlay only after the independent-of-build gate passes."""
import argparse
import json
from pathlib import Path

from v27.build import notebook as v27_notebook, code
from v28.build import MARKER, OLD_PRINT
from .__main__ import arguments, load_inputs, validate_result, check_dest


def notebook(source):
    from build_v18 import assemble
    parts=code(v27_notebook(source))
    if sum(c.count(MARKER) for c in parts)!=1 or sum(c.count(OLD_PRINT) for c in parts)!=1:
        raise ValueError("Unexpected V27 notebook layout")
    body=Path(__file__).with_name("runtime.py").read_text()
    hook=(MARKER+"\n"
        +"v29_runtime=V27ModuleType('v29_runtime')\n"
        +f"exec(compile({body!r},'v29_runtime.py','exec'),v29_runtime.__dict__)\n"
        +"v27_result=v29_runtime.route(v27_result,v27_test.STUDYTYPE,v27_terms)")
    parts=[c.replace(MARKER,hook).replace(OLD_PRINT,
        "V29: 90% V27 rank + 10% exact hazard; same-run V18B registry preserved exactly.")
        for c in parts]
    return assemble("# V29 • Fixed hazard-only diversification\n"
        "90% V27 trial rank + 10% exact discrete-hazard rank. "
        "V18B fits run once; registry unchanged. Attach pinned SurvivalPFN v0.1 offline version 1. "
        "Evidence is exact registry-proxy replay, not independent clinical trial validation.",parts)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    arguments(a);args=a.parse_args()
    check_dest(args)
    p,exact,core=load_inputs(args)
    validate_result(args.results,core,p,exact)
    path=args.results/"novartis_v29.ipynb"
    path.write_text(json.dumps(notebook(args.source.read_text()),indent=1,ensure_ascii=False))
    print(path,"built only; run on Kaggle before submission.")


if __name__=="__main__": main()

"""Build V28 only from a passing full exact-cache evaluation."""
import argparse
import json
from pathlib import Path

from v27.build import notebook as v27_notebook, code
from .__main__ import arguments, load_inputs, validate_result, check_dest

MARKER = "v27_result=v27_runtime.route(v27_ref,v27_test.STUDYTYPE,v27_terms)"
OLD_PRINT = "V27 trial-only 20% exact Probit correction; same-run V18B registry preserved exactly."


def notebook(source):
    from build_v18 import assemble
    parts = code(v27_notebook(source))
    if sum(c.count(MARKER) for c in parts) != 1 or sum(c.count(OLD_PRINT) for c in parts) != 1:
        raise ValueError("Unexpected V27 notebook layout")
    body = Path(__file__).with_name("runtime.py").read_text()
    hook = (MARKER + "\n"
        + "v28_runtime=V27ModuleType('v28_runtime')\n"
        + f"exec(compile({body!r},'v28_runtime.py','exec'),v28_runtime.__dict__)\n"
        + "v27_result=v28_runtime.route(v27_result,v27_test.STUDYTYPE,v27_terms)")
    parts = [c.replace(MARKER, hook).replace(OLD_PRINT,
        "V28: 90% V27 rank + 5% hazard + 5% DK; same-run V18B registry preserved exactly.")
        for c in parts]
    return assemble("# V28 • Fixed hazard/DK diversification\n"
        "90% V27 trial rank + 5% exact discrete-hazard rank + 5% exact DK rank. "
        "The existing V18B fit runs only once. Registry unchanged. "
        "Attach SurvivalPFN v0.1 offline version 1. Exact cached validation is registry-proxy evidence.", parts)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    arguments(a)
    args = a.parse_args()
    check_dest(args)
    p, exact, core = load_inputs(args)
    validate_result(args.results, core, p, exact)
    book = notebook(args.source.read_text())
    path = args.results / "novartis_v28.ipynb"
    path.write_text(json.dumps(book, indent=1, ensure_ascii=False))
    print(path, "built only. Execute on Kaggle and verify before submission.")


if __name__ == "__main__":
    main()

"""Explicit smoke-only V30 Kaggle packaging; never changes the promotion gate.

Keep this entry point OUTSIDE v30/ so the existing smoke/cache code hashes
remain valid. It invokes the unchanged production notebook generator.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from v20 import search
from v30 import __main__ as v30
from v30.build import notebook
from v27.build import code

KERNEL_SLUG="novartis-v30-exploratory"
TITLE="Novartis V30 Exploratory"
BOOK_NAME="novartis_v30_exploratory.ipynb"
UPLOAD=Path("artifacts/kaggle/v30-exploratory")


def check_smoke(decision):
    if (decision.get("protocol")!=v30.PROTOCOL or decision.get("mode")!="smoke"
            or decision.get("folds")!=2 or decision.get("promote") is not False
            or set(decision.get("gain",{}))!={"original","repeat"}
            or set(decision.get("wins",{}))!={"original","repeat"}
            or any(not np.isfinite(g) or g<=0 for g in decision["gain"].values())
            or any(w!=1 for w in decision["wins"].values())):
        raise ValueError("Expected reconstructed two-fold V30 smoke with two positive gains")


def metadata(owner,gpu=False):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",owner):
        raise ValueError("Invalid Kaggle username")
    return dict(id=f"{owner}/{KERNEL_SLUG}",title=TITLE,code_file=BOOK_NAME,
        language="python",kernel_type="notebook",is_private="true",
        enable_gpu="true" if gpu else "false",enable_internet="false",
        dataset_sources=["leoprovorov/survivalpfn-v01-offline"],
        competition_sources=["novartis-breastcancer"],kernel_sources=[],model_sources=[])


def mark_exploratory(book):
    # Change ONLY Markdown, not a single executable model instruction.
    before=code(book)
    cells=book["cells"]
    if not cells or cells[0]["cell_type"]!="markdown":
        raise ValueError("Unexpected V30 title cell")
    note=("**Exploratory submission: two verified smoke folds only.** "
          "The material-gain, full-grid and domain-transport promotion gates "
          "have not passed. V27 remains the confirmed incumbent. No external "
          "data or local fitted model is embedded.\n\n")
    cells[0]["source"]=(note+"".join(cells[0]["source"])).splitlines(keepends=True)
    if code(book)!=before:
        raise ValueError("Executable notebook unexpectedly changed")
    return book


def build(args):
    if not args.acknowledge_smoke_only:
        raise ValueError("Explicit --acknowledge-smoke-only required")
    import features as engine
    v30.check_paths(args)
    dest=UPLOAD.resolve()
    for p in (args.results_root.resolve(),args.cache.resolve(),args.root.resolve(),args.source.resolve()):
        if p==dest or p in dest.parents or dest in p.parents:
            raise ValueError("Exploratory package overlaps protected local inputs/results")
    # Full verified V27, pinned source/PFN, and cached reconstruction of
    # the two smoke folds. No quick/full/domain V30 fits or bypass via
    # unchecked CSV. The full production builder remains untouched.
    state=v30.load(args)
    smoke=args.results_root/"smoke"
    decision=v30.verify_stage(state,smoke,"smoke")
    check_smoke(decision)
    print("Verified V30 smoke and V27 provenance; no expensive local fits.",flush=True)
    book=mark_exploratory(notebook(args.source.read_text(),Path(engine.__file__).read_text()))
    meta=metadata(args.owner,args.gpu)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    if set(p.name for p in dest.iterdir())-{BOOK_NAME,"kernel-metadata.json"}:
        raise ValueError("Unexpected files in upload directory; keep it notebook-only")
    (dest/BOOK_NAME).write_text(json.dumps(book,indent=1,ensure_ascii=False))
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
    # Store receipt separately, never package smoke captures/model parameters.
    receipt=args.results_root/"exploratory";receipt.mkdir(mode=0o700,parents=True,exist_ok=True)
    (receipt/"build_receipt.json").write_text(json.dumps(dict(
        protocol=v30.PROTOCOL,exploratory=True,promote=False,verified_smoke_folds=2,
        smoke_gain=decision["gain"],smoke_manifest_sha256=search.digest(smoke/"manifest.json"),
        notebook_sha256=search.digest(dest/BOOK_NAME),kernel=meta["id"],
        full_and_domain_gates_verified=False),indent=2))
    print(dest,"ready for kaggle kernels push; NOT submitted.\n"
          "Exploratory only: full and domain gates not verified.",flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    v30.arguments(a)
    a.add_argument("--acknowledge-smoke-only",action="store_true")
    a.add_argument("--owner",default="simonkosgei")
    a.add_argument("--gpu",action="store_true",help="Use only if matching your successful V27 setup")
    args=a.parse_args()
    os.umask(0o077)
    if not args.acknowledge_smoke_only:
        a.error("This is not a promoted model; explicitly pass --acknowledge-smoke-only")
    build(args)


if __name__=="__main__":
    main()

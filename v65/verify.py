"""Check the fitted V65 notebook against module inference on a test-only preview."""
import json
import os
from pathlib import Path
import tempfile

from .build import ROOT, BOOK, DEST, MODEL, verify
from .inference import submit


def preview():
    verify()
    book = json.loads((DEST/BOOK).read_text())
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root = work/"data/raw"
        root.mkdir(parents=True)
        for name in ("test", "test.csv", "sample_submission.csv"):
            (root/name).symlink_to(ROOT/"data/raw"/name, target_is_directory=name=="test")
        try:
            os.chdir(work)
            scope = {}
            for cell in book["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    exec(compile(code, cell["id"], "exec"), scope)
            submit(json.loads((ROOT/MODEL).read_text()), root, work/"local.csv")
            if (work/"local.csv").read_bytes() != (work/"submission.csv").read_bytes():
                raise ValueError("Preview differs from module output")
        finally:
            os.chdir(original)
    print("V65 notebook and module predictions match exactly")


if __name__ == "__main__":
    preview()

"""Runtime checks surrounding the unmodified V13 scoring script."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_bundle(folder, expected_checkpoint, expected_source):
    checkpoint = folder/"survivalpfn_v0.1.pt"
    code = sorted((folder/"survivalpfn-inference"/"survivalpfn").rglob("*.py"))
    if (not code or digest(checkpoint)!=expected_checkpoint or
            hashlib.sha256(b"".join(path.read_bytes() for path in code)).hexdigest()!=expected_source):
        raise ValueError("Attach the pinned SurvivalPFN v0.1 offline bundle, version 1")
    return checkpoint


def validate_output(root, path):
    sample, test, out = [pd.read_csv(f,dtype={"USUBJID":str})
                         for f in [root/"sample_submission.csv",root/"test.csv",path]]
    for data in [sample,test,out]:
        if (data.empty or data.USUBJID.isna().any() or not data.USUBJID.is_unique
                or set(data.USUBJID)!=set(test.USUBJID)):
            raise ValueError("Missing, duplicated or unexpected patients")
    if (list(out)!=["USUBJID","prediction"] or list(sample)!=list(out)
            or not test.STUDYTYPE.isin([1,2]).all() or not np.isfinite(out.prediction).all()):
        raise ValueError("Invalid V13 submission")
    return test.STUDYTYPE.eq(1).any()


# Observe checkpoint opens in the child only. No modifications to the reference file.
LAUNCH = """
import os, runpy, sys
script, checkpoint, marker = sys.argv[1:]
def record(event, args):
    if event == "open" and isinstance(args[0],str) and args[0].endswith("survivalpfn_v0.1.pt"):
        if os.path.realpath(args[0]) == os.path.realpath(checkpoint):
            with open(marker,"w") as out:
                out.write("checkpoint opened")
sys.addaudithook(record)
sys.argv = [script]
runpy.run_path(script,run_name="__main__")
"""


def run_reference(source, expected, root, checkpoint):
    if hashlib.sha256(source.encode()).hexdigest()!=expected:
        raise ValueError("V13 source digest mismatch")
    output = Path("submission.csv")
    if output.exists():
        raise FileExistsError("Start in a clean working directory to avoid stale submissions")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp)/"novartis-bc-v13-peak-072.py"
        marker = Path(tmp)/"checkpoint_used"
        script.write_bytes(source.encode())
        try:
            subprocess.run([sys.executable,"-c",LAUNCH,str(script),str(checkpoint),str(marker)],check=True)
            trial = validate_output(root,output)
            if trial and not marker.exists():
                raise RuntimeError("Trial present but no verified PFN checkpoint open. Inspect V13 logs.")
            print("V13 output verified. PFN checkpoint observed:",marker.exists())
        except Exception:
            if output.is_file():
                output.rename(Path(tmp)/"rejected.csv")
            raise

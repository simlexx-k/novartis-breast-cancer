"""Exercise cache selection without training the full ensemble."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from . import evaluate as ev


class CacheTest(unittest.TestCase):
    def test_inference_does_not_see_validation_outcomes(self):
        from . import source

        patients = pd.DataFrame({"USUBJID": list(map(str, range(20))),
                                 "PROGRESS": [0, 1] * 10, "PROGRESSDAY": np.arange(100, 120)})
        model = Mock()
        model.rankings.return_value = {"P": np.arange(4)}
        stages = {name: np.arange(4) for name in ev.STAGES}
        with (patch.object(ev, "_data", return_value=(patients, {})),
              patch.object(source, "THREADS", 1),
              patch.object(source, "fit_model", return_value=model),
              patch.object(source, "public_stages", return_value=(stages, {}, None, None)) as stages_fn,
              patch.object(source, "day99_final", return_value=stages["final"]),
              contextlib.redirect_stdout(io.StringIO())):
            _, frame = ev.evaluate_fold(("data", "registry_a", 8101, 1, True, 1))
        for query in (model.prepare.call_args.args[0], model.rankings.call_args.args[0],
                      stages_fn.call_args.args[3]):
            self.assertFalse(set(source.TARGETS).intersection(query.columns))
            self.assertEqual(list(query.USUBJID), list(frame.USUBJID))
        self.assertIn("e", frame)

    def test_separate_modes_and_resume(self):
        def fake(job):
            _, split, seed, fold, quick, _ = job
            row = dict(split=split, seed=seed, fold=fold)
            row.update({f"stage_{s}": .6 if quick else .7 for s in ev.STAGES})
            return row, pd.DataFrame({"risk": [row["stage_final"]]})

        with TemporaryDirectory() as tmp, patch.object(ev, "evaluate_fold", side_effect=fake) as fit:
            dest = Path(tmp)
            parts = dest / "parts"
            parts.mkdir()
            for ext in ("csv", "json"):
                (parts / f"registry_a_8101_1.{ext}").write_text("legacy")
            for full, calls in [(False, 1), (True, 2), (True, 2), (False, 2)]:
                with contextlib.redirect_stdout(io.StringIO()):
                    ev.main(["--seeds", "8101", "--folds", "1", "--dest", tmp]
                            + (["--full"] if full else []))
                self.assertEqual(fit.call_count, calls)
                self.assertEqual(json.loads((dest/"run.json").read_text())["quick"], not full)
                self.assertEqual(pd.read_csv(dest/"oof.csv").risk.iloc[0], .7 if full else .6)

    def test_matched_references(self):
        with TemporaryDirectory() as tmp, patch.object(ev, "REFERENCE", Path(tmp)):
            f = pd.DataFrame({"split": ["a","a"], "seed": [1,1], "fold": [1,2],
                              "ref_v20": [.6,.7]})
            f.to_csv(Path(tmp)/"folds.csv", index=False)
            self.assertEqual(ev.reference_folds(f.iloc[:1]).loc["a","ref_v20"], .6)
            self.assertIsNone(ev.reference_folds(f.assign(seed=2)))

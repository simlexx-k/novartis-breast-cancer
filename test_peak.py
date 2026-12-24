"""Check the public recipe without needing patient records or model weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from peak_core import core_ranks, rank
from peak_experiment import configure
from peak_reference import SOURCE, embedded_scripts, fingerprint, load_wide, parse_reference


class PeakTests(unittest.TestCase):
    def test_ties_and_singleton(self):
        np.testing.assert_allclose(rank([7, 3, 3]), [1, .5, .5])
        np.testing.assert_equal(rank([7]), [.5])
        with self.assertRaises(ValueError):
            rank([7, np.nan])

    def test_study_branches(self):
        wide = [2, 1, 4, 5, 3]
        trio = [4, 2, 3, 1, 5]
        trial = core_ranks(1, dict(Wide_Exact=.42, Trio_ST1=.21, Day100_Trial=.21),
                           wide, trio, clinical=[4, 3, 5, 2, 1], opponent=[5, 2, 1, 3, 4],
                           pfn=[1, 5, 4, 2, 3])
        registry = core_ranks(2, dict(Wide_Exact=.39, Trio_ST2=.20, Day100_Reg=.19),
                              wide, trio, horizon=[5, 3, 1, 2, 4])
        np.testing.assert_allclose(trial, [.4, .2, 1, .8, .6])
        np.testing.assert_allclose(registry, [.4, .2, .6, 1, .8])

    def test_source_guard_and_static_extraction(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.ipynb"
            path.write_text(json.dumps({"cells": [{"cell_type": "code",
                "source": ["scored_script = 'sample'\n", "raise RuntimeError()"]}]}))
            self.assertEqual(list(embedded_scripts(path)), [(1, fingerprint("sample"))])
            with patch("peak_reference.SOURCE", path), self.assertRaises(ValueError):
                parse_reference()

    @unittest.skipUnless(SOURCE.is_file(), "Run make peak-source to check the pinned script")
    def test_pinned_weights_and_feature_filter(self):
        _, weights = parse_reference()
        for study, mass in [(1, .84), (2, .78)]:
            w = weights[f"W_T{study}"]
            self.assertEqual(len(w), 7)
            self.assertAlmostEqual(sum(w.values()), 1)
            self.assertAlmostEqual(sum(list(w.values())[:3]), mass)
        wide = load_wide()
        data = pd.DataFrame({k: range(20) for k in ["p_age", "q_score", "n_visits", "v_weight"]})
        data["p_constant"] = 1
        configure(wide, data)
        self.assertEqual(wide.clinical_fields, ["p_age", "q_score"])
        configure(wide, data, omit_qs=True)
        self.assertEqual(wide.NOSCHED, ["p_age", "v_weight"])
        self.assertEqual(wide.clinical_fields, ["p_age"])

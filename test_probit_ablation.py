"""Validate the direction, split isolation and feature membership of ablations."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from probit_ablation import omissions, select_interactions
from probit_features import feature_kernels
from trio_experiment import SPLITS


class InteractionTests(unittest.TestCase):
    def test_omit_each_once(self):
        names = tuple("burden_" + str(i) for i in range(8))
        groups = omissions(names)
        for name in names:
            self.assertEqual(set(groups["omit_" + name]), set(names) - {name})
        with self.assertRaises(ValueError):
            omissions(names[:-1])

    def test_selection_uses_mean_and_two_original_seeds(self):
        # Only 'stable' clears both rules. 'lucky' wins on one seed,
        # 'weak' on two seeds with negative overall mean.
        rows = []
        for i, seed in enumerate(SPLITS["original"]):
            for fold in range(1, 6):
                rows.append(dict(seed=seed, fold=fold, split="original", burden=.65,
                                 omit_stable=[.64, .64, .66][i],
                                 omit_lucky=[.61, .66, .66][i],
                                 omit_weak=[.64, .64, .69][i],
                                 **{"omit_tie" + str(k): .65 for k in range(5)}))
        original = pd.DataFrame(rows)
        repeat = original.assign(split="repeat", omit_stable=.99, omit_lucky=0.)
        self.assertEqual(select_interactions(pd.concat([original, repeat])), ("stable",))
        for bad in [original.iloc[1:], original.assign(omit_weak=np.nan),
                    original.replace({"fold": {5: 1}})]:
            with self.assertRaises(ValueError):
                select_interactions(bad)

    @patch("probit_features.fit_kernel_arrays")
    def test_subset_keeps_base_and_requested_columns(self, fit):
        class Schema:
            @staticmethod
            def select_usable_c3(frame):
                return ["base"]
            @staticmethod
            def prep_fit(frame):
                return None
            @staticmethod
            def prep_apply(state, frame):
                return frame.to_numpy()

        train = pd.DataFrame(dict(base=np.arange(32), burden_a=np.arange(32)+10,
                                  burden_b=np.arange(32)+20))
        query = train.iloc[:2].set_axis([50, 51])
        sets = {"small": ("burden_b",)}
        list(feature_kernels(Schema, train, train, query, sets, subsets=sets))
        x, _, z, _, _ = fit.call_args.args
        np.testing.assert_array_equal(x, train[["base", "burden_b"]])
        np.testing.assert_array_equal(z, query[["base", "burden_b"]])
        with self.assertRaises(ValueError):
            list(feature_kernels(Schema, train, train, query, sets, subsets={"small": ["invalid"]}))

"""Synthetic tests for the nested transfer evaluation contract."""
import unittest

import numpy as np
import pandas as pd

from nested_transfer import (SCENARIOS, WEIGHTS, blend_scores, holdouts,
                             run_nested, select_weight, summarize)


def inner_grid(gains):
    return pd.DataFrame([dict(fold=f, scenario=s, weight=w,
                              c_index=.65 + gains.get((s,w), 0.))
                         for f in (1,2,3) for s in SCENARIOS for w in WEIGHTS])


class NestedTransferTests(unittest.TestCase):
    def test_two_complementary_holdouts(self):
        flags = pd.DataFrame({"monitored": [False, True, False, True]})
        splits = list(holdouts(flags, ("monitored",)))
        self.assertEqual([r[0] for r in splits], ["monitored=0", "monitored=1"])
        for _, fit, val in splits:
            self.assertEqual(set(fit) | set(val), set(range(4)))
            self.assertFalse(set(fit) & set(val))

    def test_guardrail_uses_worst_scenario(self):
        gains = {(s,.10): .002 for s in SCENARIOS}
        gains.update({(s,.25): .010 for s in SCENARIOS})
        gains["no_qs", .25] = -.001
        chosen, worst = select_weight(inner_grid(gains))
        self.assertEqual(chosen, .10)
        self.assertLess(worst[.25], 0)
        self.assertEqual(select_weight(inner_grid({}))[0], 0.)
        with self.assertRaises(ValueError):
            select_weight(inner_grid(gains).iloc[:-1])

    def test_blend_indices_and_order(self):
        base = pd.Series([.2, .6, .9], index=["a", "b", "c"])
        core = pd.Series([3., 1., 2.], index=base.index)
        scores = blend_scores(base, core)
        pd.testing.assert_series_equal(scores[0.], base, check_names=False)
        np.testing.assert_allclose(scores[.5], .5*(base+core.rank(pct=True)))
        with self.assertRaises(ValueError):
            blend_scores(base,core.iloc[::-1])

    def test_outer_outcomes_do_not_select_own_weight(self):
        n = 48
        p = pd.DataFrame(dict(PROGRESS=np.arange(n)%2,
                              STUDYTYPE=2, PROGRESSDAY=100+np.arange(n)),
                         index=[f"patient{i}" for i in range(n)])
        proxy = pd.DataFrame({"monitored": np.arange(n)>=n//2}, index=p.index)
        calls = []

        def predict(fit, val):
            calls.append((set(fit), set(val)))
            self.assertFalse(set(fit) & set(val))
            idx = p.index[val]
            frame = pd.DataFrame({"base": np.linspace(.1,.9,len(idx)),
                                  "core": np.arange(len(idx))[::-1]}, index=idx)
            return {scenario:frame.copy() for scenario in SCENARIOS}

        def score(y,risk):
            # Synthetic bounded scorer, deliberately uses outcomes so that
            # altering the outer labels can change outer scores.
            return float((.4 + .2*(risk.to_numpy()*y.PROGRESS.to_numpy()).mean()))

        _, outer, choices = run_nested(p,proxy,predict,score,domains=("monitored",))
        # First outer group = indices 0..23; all inner calls must be disjoint from it.
        held = set(range(n//2))
        for fit,val in calls[:3]:
            self.assertFalse((fit|val)&held)
        self.assertEqual(calls[3][1],held)
        changed = p.copy()
        changed.loc[p.index[:n//2],"PROGRESS"] = 0
        # The other outer experiment needs enough event/censoring in its source;
        # change 20 of 24 labels and preserve two examples of each class.
        changed.iloc[:4,changed.columns.get_loc("PROGRESS")] = [0,1,0,1]
        # Retain a third event for three-fold stratification.
        changed.iloc[5,changed.columns.get_loc("PROGRESS")] = 1
        _, other, other_choices = run_nested(changed,proxy,predict,score,domains=("monitored",))
        self.assertEqual(choices.iloc[0].chosen_weight,other_choices.iloc[0].chosen_weight)
        self.assertNotEqual(outer.iloc[0].c_index,other.iloc[0].c_index)
        self.assertEqual(len(summarize(outer)),2*len(SCENARIOS))


if __name__ == "__main__":
    unittest.main()

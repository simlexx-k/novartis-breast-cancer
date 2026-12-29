"""Synthetic checks for the registry audit, plus optional local data checks."""
import ast
import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from v64.model import pairs
from v70 import source as S
from v71.build import PIN, read_anchor
from v71.ranking import v71_rank
from .audit import (paired, public_masks, split_scores, summarize, read_votes,
                    selection, diagnostic_groups, sampling_stress, other_draw_control)
from .fit import partition, first_repeat, SIZE


def direct(t, e, r, mask):
    """Reference definition, independent of the vectorized evaluator."""
    credits = []
    for i in np.flatnonzero(mask):
        for j in np.flatnonzero(mask):
            if e[i] and (t[i] < t[j] or (t[i] == t[j] and not e[j])):
                credits.append(1. if r[i] > r[j] else .5 if r[i] == r[j] else 0.)
    return np.mean(credits)


def synthetic_votes(n):
    keys = sorted(set(S.CORE_WEIGHTS["registry"]) | set(S.G_STEP["registry"]) |
                  set(S.RESOLVED["registry"]) | {"W", "C"})
    rng = np.random.default_rng(720)
    return {name: S.rank01(rng.normal(size=n)) for name in keys}


class ScoringTest(unittest.TestCase):
    def test_scoring_including_censor_event_ties(self):
        t = np.repeat(np.arange(6), 4)
        e = np.tile([1, 1, 0, 0], 6)
        masks = public_masks(len(t), 10, 15, 721)
        predictions = [t, -t, t % 3, np.ones(len(t))]
        scores = split_scores(pairs(t, e), masks, predictions)
        for k, risk in enumerate(predictions):
            for d, mask in enumerate(masks):
                for col, part in enumerate((mask, 1-mask)):
                    self.assertAlmostEqual(scores[k,d,col], direct(t,e,risk,part))

    def test_one_patient_contributes_to_only_one_side(self):
        t = np.arange(6)
        ij = pairs(t, np.ones(6))
        masks = np.array([[1, 1, 1, 0, 0, 0]])
        score = split_scores(ij, masks, [-t, np.array([-3,-4,-5,0,-1,-2])])
        # The methods disagree on every cross-subset pair.
        np.testing.assert_allclose(score, 1.)

    def test_size_and_reproducibility(self):
        masks = public_masks(SIZE, round(.35*SIZE), 25, 7202)
        np.testing.assert_array_equal(masks, public_masks(SIZE, 201, 25, 7202))
        np.testing.assert_array_equal(masks.sum(1), np.full(25, 201))
        self.assertTrue(np.isin(masks, [0, 1]).all())

    def test_rounding_phase(self):
        for d, prob in ((.01, 0.), (0., 0.), (-.01, .5), (-.02, 1.), (-.03, .5), (-.04, 0.)):
            scores = np.array([[[.65,.65]], [[.65+d,.65]]])
            self.assertAlmostEqual(summarize(scores)["minus_one"], prob)

    def test_invalid_predictions_or_partition(self):
        ij = pairs(np.arange(8), np.ones(8))
        with self.assertRaises(ValueError):
            split_scores(ij, np.ones((1,8)), [np.ones(8)])
        with self.assertRaises(ValueError):
            split_scores(ij, public_masks(8, 3, 1, 0), [np.full(8, np.nan)])
        with self.assertRaises(ValueError):
            public_masks(8, 7, 1, 0)

    def test_matches_deployed_ranking(self):
        votes = synthetic_votes(100)
        a, b = paired(votes)
        stages, z, _, _ = S.public_stages(votes, "registry", None, range(100), None)
        ref = S.day99_final(stages, z, "registry")
        np.testing.assert_array_equal(a, ref)
        np.testing.assert_array_equal(b, v71_rank(ref, votes, "registry"))
        self.assertTrue(np.any(a != b))

    def test_registry_readout_matches_original_kaggle_script(self):
        # Load only the original readout functions and literal coefficients.
        scope = {"np": np, "norm": S.norm, "rankdata": S.rankdata}
        original = read_anchor()
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), PIN)
        for node in ast.parse(original).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in {
                "CORE_WEIGHTS", "G_STEP", "RESOLVED", "NEW_WEIGHTS_FOR"
            }:
                scope[node.targets[0].id] = ast.literal_eval(node.value)
            if isinstance(node, ast.FunctionDef) and node.name in {
                "rank01", "scores_of", "solved", "public_stages", "day99_final"
            }:
                exec(compile(ast.Module([node], type_ignores=[]), "V70", "exec"), scope)
        votes = synthetic_votes(200)
        stages, z, _, _ = scope["public_stages"](votes, "registry", None, range(200), None)
        ref = scope["day99_final"](stages, z, "registry")
        np.testing.assert_array_equal(paired(votes)[0], ref)

    def test_increased_group_sampling(self):
        y = pd.DataFrame({"PROGRESSDAY": np.arange(101, 201), "PROGRESS": 1})
        flags = pd.DataFrame({k: y.PROGRESSDAY % 2 for k in ("monitored","therapy2","surveys")})
        frame = sampling_stress(y, flags, synthetic_votes(len(y)), 30).dropna(subset=["selected_share"])
        self.assertEqual(len(frame), 6)
        self.assertTrue((frame.selected_share > frame.original_share).all())

    def test_frozen_anchor_equals_single_option_selection(self):
        y = pd.DataFrame({"PROGRESSDAY": np.arange(100, 180), "PROGRESS": 1})
        votes = synthetic_votes(len(y))
        keep = public_masks(len(y), 30, 25, 720)
        ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
        expected = split_scores(ij, keep, paired(votes))
        stress = selection(y, votes, keep, candidates=4)
        for col in ("public_mean", "private_mean", "public_loss"):
            np.testing.assert_allclose(stress[stress["count"] == 1][col], summarize(expected)[col])
        frozen = stress[stress["count"] == 1]
        np.testing.assert_allclose(frozen.control_mean, frozen.public_mean)
        np.testing.assert_allclose(frozen.control_loss, frozen.public_loss)
        self.assertGreaterEqual(stress.selected_public.iloc[-1], stress.selected_public.iloc[0])

    def test_control_excludes_current_draw_and_preserves_multiplicity(self):
        delta = np.array([[.01, -.02, .03], [-.04, .05, -.06]])
        winner = np.array([0, 0, 1])
        reference = [delta[w, j] for i, w in enumerate(winner) for j in range(3) if i != j]
        control = other_draw_control(delta, winner)
        self.assertAlmostEqual(control["control_mean"], np.mean(reference))
        self.assertAlmostEqual(control["control_loss"], np.mean(np.array(reference) < 0))
        with self.assertRaises(ValueError):
            other_draw_control(delta[:, :1], winner[:1])

    def test_horizon_boundaries(self):
        t = np.arange(150, 350)
        y = pd.DataFrame({"PROGRESSDAY": t, "PROGRESS": 1})
        flags = pd.DataFrame({k: t%2 for k in ("monitored","therapy2","surveys")})
        table = diagnostic_groups(y,flags,synthetic_votes(len(y))).set_index("group")
        self.assertEqual(table.loc["event_by_180","pairs"], sum(349-x for x in range(150,280)))

    def test_bag_restoration_after_failure(self):
        fake = SimpleNamespace(probit=SimpleNamespace(bags={"m":list(range(50))}),
                               hazard=SimpleNamespace(bag=list(range(25))))
        with self.assertRaises(RuntimeError):
            with first_repeat(fake):
                self.assertEqual(fake.probit.bags["m"], list(range(5)))
                self.assertEqual(fake.hazard.bag, list(range(5)))
                raise RuntimeError
        self.assertEqual(len(fake.probit.bags["m"]), 50)
        self.assertEqual(len(fake.hazard.bag), 25)

    def test_realign_and_reject_membership_change(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"vote.csv"
            path.write_text("USUBJID,P\n03,0.3\n01,0.1\n")
            np.testing.assert_allclose(read_votes(path, ["01","03"])["P"], [.1,.3])
            with self.assertRaises(ValueError):
                read_votes(path, ["01","02"])

    @unittest.skipUnless(Path("data/raw/train.csv").is_file(), "local training split unavailable")
    def test_outcomes_held_apart(self):
        train, tabs, query, visits, y = partition()
        self.assertEqual(len(query), SIZE)
        self.assertTrue(set(train.USUBJID).isdisjoint(query.USUBJID))
        self.assertTrue(set(S.TARGETS).isdisjoint(query))
        self.assertTrue(y.index.equals(query.index))
        for group, tables in ((train, tabs), (query, visits)):
            for table in tables.values():
                self.assertTrue(table.USUBJID.isin(group.USUBJID).all())

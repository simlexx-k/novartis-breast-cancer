"""Cross-fitting, censoring, gate optimization and study isolation checks."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from domain import PANEL, DOMAINS
from mixture import (EXPERTS, blend_experts, gate_features, gate_objective,
                     inner_pairs, predict_mix, train_router)


class MixtureTests(unittest.TestCase):
    def test_gate_gradient(self):
        rng = np.random.default_rng(2)
        x = np.column_stack([np.ones(10), rng.normal(size=(10,3))])
        experts = rng.random((10,3))
        pairs = np.triu_indices(10,1)
        beta = rng.normal(size=12)
        err = check_grad(lambda b: gate_objective(b,x,experts,pairs)[0],
                         lambda b: gate_objective(b,x,experts,pairs)[1],beta)
        self.assertLess(err,1e-6)

    def test_pairs_stay_in_same_inner_fold(self):
        y = pd.DataFrame(dict(PROGRESSDAY=[120,120,200,140,141],PROGRESS=[1,0,1,0,1]))
        i,j = inner_pairs(y,np.array([0,0,0,1,1]))
        self.assertEqual(list(zip(i,j)),[(0,1),(0,2)])
        with self.assertRaises(ValueError):
            inner_pairs(y,np.arange(len(y)))

    def test_outer_labels_never_enter_experts(self):
        rng = np.random.default_rng(3)
        x = pd.DataFrame(rng.normal(size=(120,len(PANEL))),columns=PANEL)
        y = pd.DataFrame(dict(PROGRESSDAY=rng.integers(110,1300,100),PROGRESS=np.arange(100)%2))
        flags = pd.DataFrame(rng.integers(0,2,(100,3)).astype(bool),columns=DOMAINS)
        from domain import fit_panel
        with patch("mixture.fit_panel", wraps=fit_panel) as model:
            fitted = train_router(x.iloc[:100],y,flags)
            valid = []
            for call in model.call_args_list:
                train, labels, proxies, query = call.args
                self.assertTrue(labels.index.equals(train.index))
                self.assertTrue(proxies.index.equals(train.index))
                self.assertFalse(len(query.index.intersection(train.index)))
                self.assertEqual(set(query.index)|set(train.index),set(y.index))
                valid.extend(query.index)
            self.assertEqual(sorted(valid),list(y.index))
        test = x.iloc[100:]
        risk, w = predict_mix(x.iloc[:100],y,flags,test,fitted)
        np.testing.assert_allclose(w.sum(axis=1),1.)
        self.assertEqual(list(w),EXPERTS)
        self.assertTrue((w>0).all().all())
        self.assertTrue(w.std().max()>0)
        self.assertTrue(risk.index.equals(test.index))
        self.assertTrue(risk.apply(lambda a:a.between(0,1)).all().all())
        with self.assertRaises(ValueError):
            train_router(x.iloc[:100],y.iloc[::-1],flags)
        with self.assertRaises(ValueError):
            predict_mix(x.iloc[:100],y,flags,x.iloc[40:50],fitted)

    def test_gate_ignores_outcomes(self):
        x = pd.DataFrame(dict(p_nmeta=[1,2],p_ther1=[0,1],m_has=[1,0]))
        pd.testing.assert_frame_equal(gate_features(x),
            gate_features(x.assign(PROGRESS=[0,1],PROGRESSDAY=[130,210],USUBJID=[12,99])))

    def test_blend_order_and_range(self):
        base = pd.Series([.5,1.])
        scores = pd.DataFrame({"adaptive":[1.,.5]})
        np.testing.assert_allclose(blend_experts(base,scores).adaptive,[.625,.875])
        with self.assertRaises(ValueError):
            blend_experts(base,scores.iloc[::-1])
        with self.assertRaises(ValueError):
            blend_experts(base,scores*np.nan)

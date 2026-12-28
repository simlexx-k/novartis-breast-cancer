import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from .model import code_design
from v51 import model as ranker

class PairwiseTests(unittest.TestCase):
    def test_source_vocabulary(self):
        fields={'f':{0:{'a':2,'b':2},1:{'a':1},2:{'unknown':1},3:{'a':1}}}
        x,q=code_design(fields,pd.Index([0,1]),pd.Index([2,3]))
        self.assertEqual(x.shape,(2,2))
        self.assertEqual(q.nnz,1)
        self.assertEqual(q[0].nnz,0)
        self.assertGreater(q[1,0],0)
        self.assertTrue(np.isfinite(x.data).all())
    def test_sparse_objective(self):
        x=np.array([[1.,0.],[0.,1.],[-1.,0.]])
        pairs=(np.array([0,0,1]),np.array([1,2,2]),np.full(3,1/3))
        beta=np.array([.2,-.1])
        a,g=ranker.objective(beta,x,pairs,.03)
        b,h=ranker.objective(beta,csr_matrix(x),pairs,.03)
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(g,h)
        coef,info=ranker.fit(csr_matrix(x),pairs,.03)
        self.assertTrue(info['converged'])
        self.assertGreater((x@coef)[0],(x@coef)[2])
if __name__=='__main__':unittest.main()

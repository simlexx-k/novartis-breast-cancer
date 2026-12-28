import unittest
import numpy as np
from .__main__ import gate_score,learn_gate,LAM
class GateTests(unittest.TestCase):
    def test_bound(self):
        a=np.linspace(.01,1,100);b=a[::-1]
        for beta in [np.zeros(5),np.array([2.,1.,-1.,2.,-2.])]:
            z=gate_score(a,b,beta)
            self.assertTrue(np.all(np.abs(z-a)<=LAM+1e-12))
            self.assertTrue(np.all((z[:,None]-z[None,:])[(a[:,None]-a[None,:])>2*LAM]>0))
    def test_fit(self):
        a=np.linspace(.01,1,20);b=a[::-1];i,j=np.triu_indices(20,1)
        for adaptive in (False,True):
            beta=learn_gate([(a,b,j,i)],adaptive)
            self.assertEqual(beta.shape,(5,))
            self.assertTrue(np.isfinite(beta).all())
            if not adaptive:self.assertTrue(np.all(beta[1:]==0))

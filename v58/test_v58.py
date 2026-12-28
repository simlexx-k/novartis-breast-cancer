import unittest
import numpy as np
from .__main__ import decompose,km_censor
class AuditTests(unittest.TestCase):
    def test_decomposition(self):
        d=decompose(np.array([1.,0.,.5]),np.array([0.,1.,1.]))
        self.assertAlmostEqual(d['gain'],d['rescue']-d['damage'])
        self.assertAlmostEqual(d['oracle'],1.)
    def test_censor(self):
        self.assertAlmostEqual(km_censor(np.array([1,2,3]),np.array([0,1,1]),2),2/3)
if __name__=='__main__':unittest.main()

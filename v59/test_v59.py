import unittest
import numpy as np
from .__main__ import fuse,LAM
class FusionTests(unittest.TestCase):
    def test_bound(self):
        x=np.arange(100);f=fuse(x,x[::-1])
        self.assertTrue(np.all(np.abs(f[:,3]-f[:,0])<=LAM+1e-12))
        d=f[:,0,None]-f[None,:,0];z=f[:,3,None]-f[None,:,3]
        self.assertTrue(np.all(z[d>2*LAM]>0))
    def test_identity(self):
        f=fuse(np.arange(10),np.arange(10))
        np.testing.assert_allclose(f[:,0],f[:,3])

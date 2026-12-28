import unittest
import numpy as np
import pandas as pd
from .encoding import Encoder, HORIZONS

class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.ids=pd.Index(range(40))
        self.t=np.r_[np.full(20,100.),np.full(20,1000.)]
        self.e=np.ones(40,int)
        self.fields={'code':{i:{'a' if i<20 else 'b':1.} for i in self.ids}}
        self.fields['code'][40]={'a':1.}
        self.fields['code'][41]={'b':1.}
        self.fields['code'][42]={'unseen':1.}
    def test_perfect_nuisance(self):
        pred=np.repeat((self.t[:,None]<=np.array(HORIZONS)[None,:]).astype(float),1,axis=0)
        enc=Encoder().fit(self.fields,self.ids,self.t,self.e,pred)
        z=enc.transform(self.fields,pd.Index([40,41,42]))
        np.testing.assert_allclose(z['hierarchical'],0)
        np.testing.assert_allclose(z['flat'],0)
    def test_direction(self):
        enc=Encoder().fit(self.fields,self.ids,self.t,self.e,np.full((40,3),.5))
        z=enc.transform(self.fields,pd.Index([40,41,42]))['hierarchical']
        self.assertTrue((z.iloc[0]>0).all())
        self.assertTrue((z.iloc[1]<0).all())
        np.testing.assert_allclose(z.iloc[2],0)
    def test_no_overlap(self):
        enc=Encoder().fit(self.fields,self.ids,self.t,self.e,np.full((40,3),.5))
        with self.assertRaises(ValueError):
            enc.transform(self.fields,self.ids)
if __name__=='__main__':unittest.main()

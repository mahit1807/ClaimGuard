import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from optimize_fraudbench import standardize, spectral_features, threshold_at_fpr

class OptimizationTests(unittest.TestCase):
    def test_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.png';Image.new('RGB',(900,420),'red').save(p)
            q=Path(tmp)/'b.png';Image.new('L',(200,800),123).save(q)
            for f in (p,q):
                im=standardize(f)
                self.assertEqual(im.size,(320,320))
                self.assertEqual(im.mode,'RGB')
                self.assertEqual(im.getexif(),{})
                x=spectral_features(im)
                self.assertTrue(np.isfinite(x).all())
            self.assertEqual(spectral_features(standardize(p)).shape,spectral_features(standardize(q)).shape)
    def test_validation_threshold_limits_false_flags(self):
        y=np.r_[np.zeros(45,dtype=int),np.ones(10,dtype=int)]
        s=np.linspace(.01,.99,55)
        t=threshold_at_fpr(y,s)
        self.assertLessEqual((s[y==0]>=t).mean(),.05)
        self.assertEqual(int((s[y==0]>=t).sum()),2)
    def test_threshold_ties(self):
        y=np.array([0]*20+[1]*2);s=np.array([.5]*20+[.8,.9])
        t=threshold_at_fpr(y,s)
        self.assertEqual((s[y==0]>=t).sum(),0)

if __name__=='__main__':unittest.main()

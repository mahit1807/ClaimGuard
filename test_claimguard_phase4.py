import io,json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from claimguard.db import initialize
from claimguard.features import profile,build_features,ALL
from claimguard.fingerprints import fingerprint_bytes,distance,lookup,store_fingerprint
from claimguard.simulate import DAY
from train_claim_risk import threshold

class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.c=initialize(Path(self.tmp.name)/'test.sqlite')
        c=self.c
        c.executemany('INSERT INTO customers VALUES (?,?)',[('C1',0),('C2',0)])
        c.execute("INSERT INTO restaurants VALUES ('R1','Indian',0)")
        c.executemany('INSERT INTO orders VALUES (?,?,?,?,?,?,?)',[
             ('O1','C1','R1',DAY,DAY+1800,30000,30),
             ('O2','C1','R1',2*DAY,2*DAY+1800,20000,30),
             ('O3','C1','R1',4*DAY,4*DAY+1800,50000,30),
             ('O4','C2','R1',DAY,DAY+1900,15000,30)])
        c.execute("INSERT INTO claims VALUES ('Q1','O1',?,10000,'damaged_food','none',NULL,NULL,NULL,1)",(DAY+2100,))
        c.execute("INSERT INTO resolutions VALUES ('Q1',?,'confirmed_fraud',0)",(3*DAY,))
        c.commit()
    def tearDown(self):
        self.c.close();self.tmp.cleanup()
    def test_no_future_resolution_or_order(self):
        f,cust,rest,o=build_features(self.c,'O2',2*DAY+2000,10000,'damaged_food',None,None)
        self.assertEqual(cust['orders'],1)
        self.assertEqual(cust['claims'],1)
        self.assertEqual(cust['fraud_confirmed'],0)
        self.assertEqual(cust['pending'],1)
        self.assertEqual(rest['orders'],2)
        self.assertEqual(list(f),ALL)
        self.assertNotIn('simulation_gold',f)
        c2=profile(self.c,'customer','C1',3*DAY+1,'O2')
        self.assertEqual(c2['fraud_confirmed'],1)
        self.assertEqual(c2['pending'],0)
    def test_validation(self):
        with self.assertRaises(ValueError):build_features(self.c,'O2',DAY,1000,'other',None,None)
        with self.assertRaises(ValueError):build_features(self.c,'O2',2*DAY+2000,21000,'other',None,None)
    def test_duplicate_search_excludes_same_order_and_future(self):
        img=Image.fromarray(np.random.default_rng(3).integers(0,255,(80,80,3),dtype=np.uint8))
        buf=io.BytesIO();img.save(buf,format='PNG')
        fp=fingerprint_bytes(buf.getvalue())
        self.assertEqual(distance(fp,fp),0)
        self.c.execute("INSERT INTO live_claims VALUES ('L1','O4',?,1000,'other',.5,.5,'pending_review')",(DAY+2500,))
        store_fingerprint(self.c,'E1','L1',fp,DAY+2500)
        self.assertEqual(lookup(self.c,fp,DAY+2500,'O2',11),[])
        self.assertEqual(lookup(self.c,fp,DAY+2501,'O4',11),[])
        r=lookup(self.c,fp,DAY+2501,'O2',11)
        self.assertEqual(len(r),1);self.assertTrue(r[0]['same_bytes'])
    def test_threshold_ties(self):
        y=np.r_[np.zeros(40,dtype=int),np.ones(5,dtype=int)]
        s=np.r_[np.full(40,.3),np.full(5,.6)]
        t=threshold(y,s)
        self.assertLessEqual((s[y==0]>=t).mean(),.05)

if __name__=='__main__':unittest.main()

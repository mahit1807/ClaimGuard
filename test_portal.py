"""End-to-end local API integration test, using real models and temporary database."""
import io, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from portal.api import create_app
from claimguard.db import connect

CLIENT={'X-ClaimGuard-Client':'portal'}
def image(seed):
    rng=np.random.default_rng(seed)
    arr=rng.integers(0,256,(200,250,3),dtype=np.uint8)
    stream=io.BytesIO();Image.fromarray(arr).save(stream,format='JPEG',quality=90)
    return stream.getvalue()
class TestPortal(unittest.TestCase):
    def test_full_workflow(self):
        with tempfile.TemporaryDirectory() as folder:
            db=Path(folder)/'test.sqlite'
            with TestClient(create_app(db),headers=CLIENT) as api:
                def login(username):
                    api.cookies.clear()
                    response=api.post('/api/auth/login',json={'username':username,'password':'ClaimGuard!2026'})
                    self.assertEqual(response.status_code,200,response.text)
                    return response.json()
                def eligible():
                    res=api.get('/api/customer/orders')
                    self.assertEqual(res.status_code,200,res.text)
                    return next(o for o in res.json()['orders'] if not o['claim_id'])
                def submit(order,blob):
                    return api.post('/api/customer/claims',data={'order_id':order['order_id'],'requested_paise':min(order['amount_paise'],10000),'reason':'damaged_food'},files={'image':('test.jpg',blob,'image/jpeg')})
                def decision(cid,outcome,note,amount=0):
                    return api.post('/api/admin/claims/'+cid+'/decision',json={'outcome':outcome,'note':note,'refund_paise':amount})
                self.assertEqual(api.get('/api/admin/dashboard').status_code,401)
                self.assertEqual(api.get('/api/health',headers={'Host':'untrusted.example'}).status_code,400)
                self.assertEqual(api.post('/api/auth/login',json={'username':'reviewer','password':'wrong'}).status_code,401)
                login('customer1')
                self.assertEqual(api.get('/api/admin/dashboard').status_code,403)
                order1=eligible()
                self.assertEqual(submit(order1,b'not an image').status_code,400)
                blob=image(1234)
                res=submit(order1,blob);self.assertEqual(res.status_code,201,res.text);cid1=res.json()['claim_id']
                res=submit(order1,blob);self.assertEqual(res.status_code,400,res.text)
                detail=api.get('/api/customer/claims/'+cid1).json()
                self.assertNotIn('snapshot',detail)
                self.assertNotIn('analysis_history',detail)
                eid=detail['evidence'][0]['evidence_id']
                self.assertEqual(api.get('/api/evidence/'+eid).status_code,200)
                login('customer2')
                self.assertEqual(api.get('/api/customer/claims/'+cid1).status_code,404)
                self.assertEqual(api.get('/api/evidence/'+eid).status_code,404)
                self.assertEqual(submit(order1,blob).status_code,404)
                order2=eligible()
                res=submit(order2,blob);self.assertEqual(res.status_code,201,res.text);cid2=res.json()['claim_id']
                login('reviewer')
                dash=api.get('/api/admin/dashboard').json()
                self.assertEqual(dash['counts']['orders'],100000)
                self.assertEqual(dash['counts']['live_claims'],8)
                review=api.get('/api/admin/claims/'+cid2).json()
                self.assertIsInstance(review['snapshot']['image']['score'],float)
                matches=review['snapshot']['image']['duplicate_matches']
                self.assertTrue(any(m['same_bytes'] and m['order_id']==order1['order_id'] and m['preview_available'] for m in matches),matches)
                self.assertEqual(api.get('/api/evidence/'+eid).status_code,200)
                runs=review['analysis_history']
                self.assertEqual(len(runs),1)
                self.assertEqual(runs[0]['duplicate_count'],1)
                self.assertEqual(runs[0]['image_model'],'efficientnet_b0_augmented_genuine')
                priority=api.get('/api/admin/claims?status=pending_review&sort=priority').json()
                self.assertEqual([r['risk_score'] for r in priority],sorted([r['risk_score'] for r in priority],reverse=True))
                self.assertEqual(api.get('/api/admin/claims?sort=bad').status_code,400)
                self.assertEqual(api.get('/api/admin/models').status_code,200)
                self.assertEqual(api.get('/api/admin/profiles/customer').status_code,200)
                self.assertEqual(api.get('/api/admin/profiles/restaurant').status_code,200)
                self.assertEqual(decision(cid2,'approved','Invalid amount check',10**9).status_code,400)
                self.assertEqual(decision(cid2,'needs_evidence','Please attach a different photo.').status_code,200)
                login('customer2')
                self.assertEqual(api.get('/api/customer/claims/'+cid2).json()['review_status'],'needs_evidence')
                self.assertEqual(api.post('/api/customer/claims/'+cid2+'/evidence',files={'image':('second.jpg',image(666),'image/jpeg')}).status_code,200)
                self.assertEqual(api.get('/api/customer/claims/'+cid2).json()['review_status'],'pending_review')
                login('reviewer')
                runs=api.get('/api/admin/claims/'+cid2).json()['analysis_history']
                self.assertEqual(len(runs),2)
                self.assertEqual(runs[1]['duplicate_count'],1)
                self.assertEqual(runs[0]['duplicate_count'],0)
                self.assertNotEqual(runs[0]['evidence_id'],runs[1]['evidence_id'])
                self.assertEqual(decision(cid2,'approved','Manual review completed. Test only.',min(order2['amount_paise'],5000)).status_code,200)
                self.assertEqual(decision(cid2,'declined','Attempt to resolve again.').status_code,400)
                self.assertEqual(decision(cid1,'declined','Manual review test decision.').status_code,200)
                login('customer2')
                detail=api.get('/api/customer/claims/'+cid2).json()
                self.assertEqual(detail['review_status'],'approved')
                self.assertEqual(detail['refund_paise'],min(order2['amount_paise'],5000))
                self.assertEqual(len(detail['evidence']),2)
                self.assertEqual([e['event_type'] for e in detail['events']],['submitted','needs_evidence','evidence_uploaded','approved'])
                self.assertEqual(api.post('/api/auth/logout').status_code,200)
                self.assertEqual(api.get('/api/me').status_code,401)
            c=connect(db,readonly=True)
            self.assertEqual(c.execute('PRAGMA integrity_check').fetchone()[0],'ok')
            self.assertEqual(c.execute('PRAGMA foreign_key_check').fetchall(),[])
            c.close()
            # Reopening preserves all claim and review records without reseeding.
            with TestClient(create_app(db),headers=CLIENT) as api:
                login('reviewer')
                dash=api.get('/api/admin/dashboard').json()
                self.assertEqual(dash['counts']['live_claims'],8)
                self.assertEqual(dash['counts']['approved'],1)
                self.assertEqual(dash['counts']['declined'],1)
                self.assertEqual(len(api.get('/api/admin/claims/'+cid2).json()['analysis_history']),2)
if __name__=='__main__':unittest.main(verbosity=2)

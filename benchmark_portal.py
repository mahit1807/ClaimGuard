"""Measure local API submission latency on non-photo software test fixtures."""
import argparse,json,platform,tempfile,time
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from portal.api import create_app
from test_portal import image,CLIENT

def benchmark(n):
    timings=[]
    with tempfile.TemporaryDirectory() as d:
        with TestClient(create_app(Path(d)/'bench.sqlite'),headers=CLIENT) as api:
            for username in ('customer1','customer2'):
                api.cookies.clear()
                api.post('/api/auth/login',json={'username':username,'password':'ClaimGuard!2026'}).raise_for_status()
                orders=[o for o in api.get('/api/customer/orders').json()['orders'] if not o['claim_id']]
                for order in orders:
                    blob=image(500+len(timings))
                    start=time.perf_counter()
                    response=api.post('/api/customer/claims',data={'order_id':order['order_id'],'requested_paise':min(5000,order['amount_paise']),'reason':'damaged_food'},files={'image':('fixture.jpg',blob,'image/jpeg')})
                    response.raise_for_status()
                    timings.append((time.perf_counter()-start)*1000)
                    if len(timings)>=n:break
                if len(timings)>=n:break
    warm=np.asarray(timings[1:])
    if len(warm)<2:raise ValueError('Not enough eligible orders to measure')
    return {'mode':'local TestClient; no network; single serial request; generated software test JPEGs; actual model and database',
            'platform':platform.platform(),'samples':len(timings),'fixture_size':[250,200],
            'first_upload_ms':round(timings[0],1),'warm_samples':len(warm),'warm_p50_ms':round(float(np.median(warm)),1),'warm_p95_ms':round(float(np.quantile(warm,.95)),1),
            'warning':'Small environment-specific timing sample; no GPU or concurrent load benchmark; not a production SLA.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=15);p.add_argument('--out',type=Path,default=Path('outputs/phase6/latency.json'));a=p.parse_args()
    report=benchmark(a.n);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

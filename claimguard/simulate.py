"""Generate a deterministic, explicitly simulated delivery marketplace.

Image scores are resampled from Phase 3 feature pools separately for train, validation and test.
They are simulated evidence associations, not real linked customer/refund events.
"""
import argparse,csv,json,math
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import joblib
from .db import initialize

DAY=86400
START=int(datetime(2025,1,1,tzinfo=timezone.utc).timestamp())
TRAIN_END=START+240*DAY
VAL_END=START+300*DAY
END=START+365*DAY
REASONS=['damaged_food','missing_item','wrong_item','late_delivery','other']

def sigmoid(x):return 1/(1+np.exp(-x))
def phase(t):return 'train' if t<TRAIN_END else ('val' if t<VAL_END else 'test')

def load_image_pools(root=Path('.')):
    cache=root/'data/fraudbench/optimized_features/efficientnet_b0.npz'
    if not cache.exists():
        # The reproducible artifact includes numeric score pools, not benchmark photos.
        cached=root/'outputs/phase4/image_score_pools.csv'
        with cached.open() as file:
            buckets={}
            for r in csv.DictReader(file):buckets.setdefault((r['split'],int(r['image_label'])),[]).append(float(r['score']))
        return {k:np.asarray(v) for k,v in buckets.items()}
    f=root/'outputs/fraudbench/split.csv'
    with f.open() as fh:
        rows=[r for r in csv.DictReader(fh) if r['split']!='excluded_holdout']
    with np.load(root/'data/fraudbench/optimized_features/efficientnet_b0.npz') as npz:x=npz['standard']
    assert len(x)==len(rows)
    head=joblib.load(root/'outputs/augmented/classifier.joblib')
    scores=head.predict_proba(x)[:,1]
    pools={}
    for split in ('train','val','test'):
        for label in (0,1):
            v=np.array([s for s,r in zip(scores,rows) if r['split']==split and int(r['label'])==label])
            if len(v)==0:raise ValueError('Empty image score pool')
            pools[(split,label)]=v
    return pools

def generate(path,orders_n=100000,customers_n=6000,restaurants_n=180,seed=42):
    rng=np.random.default_rng(seed)
    pools=load_image_pools()
    c=initialize(path)
    # IDs are synthetic and random. No names, addresses, protected traits or real identities.
    customer_ids=[f'C{i:05d}' for i in range(customers_n)]
    restaurant_ids=[f'R{i:04d}' for i in range(restaurants_n)]
    join_days=rng.integers(-180,250,customers_n)
    joins=START+join_days*DAY
    cuisine=rng.choice(['Indian','Chinese','Pizza','Cafe','South Indian','Continental'],restaurants_n)
    c.executemany('INSERT INTO customers VALUES (?,?)',[(x,int(t)) for x,t in zip(customer_ids,joins)])
    c.executemany('INSERT INTO restaurants VALUES (?,?,?)',[(x,str(y),START-180*DAY) for x,y in zip(restaurant_ids,cuisine)])
    # Latent factors shape the generator but are deliberately excluded from the database/features.
    user_order_weight=rng.lognormal(.0,.85,customers_n)
    reporting=rng.beta(5,2,customers_n)
    opportunistic=rng.random(customers_n)<.075
    abuse_propensity=rng.beta(1.1,5,customers_n)*opportunistic
    restaurant_pop=rng.lognormal(.0,.75,restaurants_n);restaurant_pop/=restaurant_pop.sum()
    restaurant_quality=rng.beta(1.7,24,restaurants_n)
    order_rows=[];pending_claims=[]
    days=np.sort(rng.integers(0,365,orders_n))
    # precompute active-customer distributions per day
    for d in np.unique(days):
        n=int((days==d).sum());active=np.flatnonzero(join_days<=d)
        probabilities=user_order_weight[active];probabilities/=probabilities.sum()
        us=rng.choice(active,n,p=probabilities);rs=rng.choice(restaurants_n,n,p=restaurant_pop)
        seconds=np.sort(rng.integers(0,DAY-3600,n))
        for ui,ri,sec in zip(us,rs,seconds):
            k=len(order_rows)+1;oid=f'O{k:07d}'
            order_time=START+int(d)*DAY+int(sec)
            promised=int(rng.integers(25,66))
            delay=int(np.clip(rng.normal(3,12),-20,70))
            if rng.random()<.07:delay+=int(rng.integers(15,50))
            elapsed=max(10,promised+delay);delivered=order_time+elapsed*60
            amount=int(np.clip(rng.lognormal(np.log(42000),.52),10000,220000))
            order_rows.append((oid,customer_ids[ui],restaurant_ids[ri],order_time,delivered,amount,promised))
            quality=float(restaurant_quality[ri])
            # Genuine defects and lateness independent of a customer's eventual fraud label.
            real_problem=rng.random()<min(.5,quality+.0017*max(0,delay))
            valid_claim=real_problem and rng.random()<float(reporting[ui])*.68
            abuse_claim=(not valid_claim) and rng.random()<(.004+float(abuse_propensity[ui])*.18)
            if not (valid_claim or abuse_claim):continue
            fraud=int(abuse_claim)
            reason=str(rng.choice(REASONS,p=[.36,.25,.18,.13,.08] if fraud else [.28,.27,.18,.20,.07]))
            if delay>30 and not fraud and rng.random()<.6:reason='late_delivery'
            # Legitimate claimants can request full refunds; fraudsters need not.
            fraction=float(rng.beta(4,2) if fraud else rng.beta(3,2.5))
            if rng.random() < (.29 if fraud else .17): fraction=1.
            requested=max(100,min(amount,int(fraction*amount)))
            delta=int(rng.lognormal(np.log(1800 if fraud else 3300),1.15))
            at=delivered+max(120,min(delta,4*DAY))
            if at>=END:continue
            evidence_prob=.88 if reason in ('damaged_food','wrong_item') else .53
            evidence_kind='none'
            if rng.random()<evidence_prob:
                # An AI-altered image is a noisy signal, never equivalent to fraud.
                alt_p=.58 if fraud else .025
                evidence_kind='ai_altered' if rng.random()<alt_p else 'genuine'
            pending_claims.append((at,oid,ui,ri,requested,reason,evidence_kind,fraud,amount))
    c.executemany('INSERT INTO orders VALUES (?,?,?,?,?,?,?)',order_rows)
    evidence_claims=[];claim_rows=[];resolutions=[]
    for idx,item in enumerate(sorted(pending_claims),1):
        at,oid,ui,ri,requested,reason,kind,fraud,amount=item
        cid=f'Q{idx:06d}'
        image_score=None;dup_dist=None;dup_source=None
        if kind!='none':
            image_score=float(rng.choice(pools[(phase(at),int(kind=='ai_altered'))]))
            # Explicit synthetic reuse scenario; actual duplicate matcher is validated independently.
            if evidence_claims and rng.random()<(.25 if fraud else .020):
                dup_source=str(rng.choice(evidence_claims[-1200:]))
                dup_dist=int(rng.choice([0,1,2,3,4,5,6],p=[.25,.15,.15,.15,.12,.10,.08]))
            evidence_claims.append(cid)
        claim_rows.append((cid,oid,at,requested,reason,kind,image_score,dup_dist,dup_source,fraud))
        reviewed=at+int(rng.integers(1,11))*DAY+int(rng.integers(0,DAY))
        if fraud:
            outcome=str(rng.choice(['confirmed_fraud','inconclusive','confirmed_valid'],p=[.66,.25,.09]))
        else:
            outcome=str(rng.choice(['confirmed_valid','inconclusive','confirmed_fraud'],p=[.91,.087,.003]))
        paid=0 if outcome=='confirmed_fraud' else (requested if rng.random()<(.94 if not fraud else .65) else 0)
        resolutions.append((cid,reviewed,outcome,paid))
    c.executemany('INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?)',claim_rows)
    c.executemany('INSERT INTO resolutions VALUES (?,?,?,?)',resolutions)
    c.commit()
    stats={'synthetic':True,'seed':seed,'orders':len(order_rows),'customers':customers_n,'restaurants':restaurants_n,
           'claims':len(claim_rows),'simulated_fraud_claims':sum(r[-1] for r in claim_rows),
           'image_scores':sum(r[6] is not None for r in claim_rows),'duplicate_events':sum(r[8] is not None for r in claim_rows),
           'period':{'start':START,'train_end':TRAIN_END,'validation_end':VAL_END,'end':END},
           'image_pool_sizes':{f'{k[0]}_{k[1]}':len(v) for k,v in pools.items()},
           'warning':'Synthetic generator assumptions. Results do not establish real refund fraud detection efficacy.'}
    c.close()
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--db',type=Path,default=Path('outputs/phase4/claimguard.sqlite'))
    p.add_argument('--orders',type=int,default=100000)
    a=p.parse_args()
    s=generate(a.db,orders_n=a.orders)
    (a.db.parent/'simulation_report.json').write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2))

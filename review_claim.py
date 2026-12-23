"""CLI for a real image and simulated order. The prototype only queues human review."""
import argparse,json,uuid
from pathlib import Path
from claimguard.db import connect
from claimguard.features import build_features
from claimguard.fingerprints import fingerprint,lookup,store_fingerprint
from claimguard.risk import score_claim
from claimguard.simulate import END,REASONS

def submit(db,order_id,requested_paise,reason,at,photo=None,artifacts=Path('outputs/phase4'),
           image_artifacts=Path('outputs/augmented'),image_signal=None):
    # Analyze content before opening a write transaction; no image bytes retained.
    imscore=None;fp=None
    if photo is not None:
        from infer_optimized import ImageSignal
        from optimize_fraudbench import standardize
        fp=fingerprint(photo)
        engine=image_signal or ImageSignal(image_artifacts)
        imscore=float(engine.score([standardize(photo,engine.spec['quality'])])[0])
        image_flag=imscore>=engine.spec['threshold']
    else:image_flag=False
    duplicate_threshold=json.loads((artifacts/'duplicate_report.json').read_text())['validation']['threshold']
    c=connect(db)
    try:
        c.execute('BEGIN IMMEDIATE')
        # Prevent duplicate submissions on the same order in this prototype.
        existing=c.execute('SELECT claim_id FROM claims WHERE order_id=? UNION ALL SELECT claim_id FROM live_claims WHERE order_id=?',(order_id,order_id)).fetchone()
        if existing:raise ValueError('This order already has a claim; review the existing claim instead.')
        matches=lookup(c,fp,at,order_id,duplicate_threshold) if fp is not None else []
        dup=matches[0]['distance'] if matches else None
        f,customer,restaurant,order=build_features(c,order_id,at,requested_paise,reason,imscore,dup)
        risk=score_claim(artifacts/'risk_model.joblib',f)
        cid='LIVE-'+uuid.uuid4().hex[:16]
        c.execute('INSERT INTO live_claims VALUES (?,?,?,?,?,?,?,?)',(cid,order_id,at,requested_paise,reason,imscore,risk['review_score'],'pending_review'))
        if fp:store_fingerprint(c,'E-'+uuid.uuid4().hex[:16],cid,fp,at)
        c.commit()
        return {'claim_id':cid,'order_id':order_id,'submitted_at':at,'customer_id':order['customer_id'],
                'restaurant_id':order['restaurant_id'],'claim_status':'pending_review','requested_rupees':requested_paise/100,
                'image':{'score':imscore,'image_review_flag':bool(image_flag),'duplicate_matches':matches[:5],
                         'note':'Image scores and matches require review. Raw uploads are not retained in this CLI.'},
                'customer_profile':customer,'restaurant_profile':restaurant,'risk':risk,
                'operator_flags':(['image provenance concern'] if image_flag else [])+(['similar evidence on earlier order'] if matches else []),
                'warning':'Simulated transaction history, experimental image model, and no automatic refund decision.'}
    except Exception:
        c.rollback();raise
    finally:c.close()

def demo(db,photo,artifacts,image_artifacts):
    from infer_optimized import ImageSignal
    c=connect(db,readonly=True)
    orders=c.execute("""SELECT o.order_id,o.customer_id,o.amount_paise FROM orders o
        WHERE o.delivered_at<? AND NOT EXISTS(SELECT 1 FROM claims q WHERE q.order_id=o.order_id)
         AND NOT EXISTS(SELECT 1 FROM live_claims q WHERE q.order_id=o.order_id)
        ORDER BY o.delivered_at DESC LIMIT 100""",(END,)).fetchall()
    c.close()
    if not orders:raise ValueError('No eligible demo orders')
    first=orders[0];second=next(r for r in orders if r['customer_id']!=first['customer_id'])
    engine=ImageSignal(image_artifacts)
    result=[]
    for i,order in enumerate([first,second]):
        result.append(submit(db,order['order_id'],int(order['amount_paise']*.65),'damaged_food',END+60+i*60,photo,
                             artifacts,image_artifacts,engine))
    assert len(result[0]['image']['duplicate_matches'])==0
    assert result[1]['image']['duplicate_matches'][0]['same_bytes']
    assert result[1]['image']['duplicate_matches'][0]['claim_id']==result[0]['claim_id']
    return {'mode':'Two different synthetic orders with same research photo; intentional integration test.',
            'reviews':result}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',type=Path,default=Path('outputs/phase4/claimguard.sqlite'))
    p.add_argument('--artifacts',type=Path,default=Path('outputs/phase4'))
    p.add_argument('--image-artifacts',type=Path,default=Path('outputs/augmented'))
    p.add_argument('--order-id');p.add_argument('--amount-rupees',type=float);p.add_argument('--reason',choices=REASONS,default='damaged_food')
    p.add_argument('--at',type=int,default=END+60);p.add_argument('--photo',type=Path)
    p.add_argument('--demo',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.demo:
        if a.photo is None:p.error('--demo requires --photo')
        r=demo(a.db,a.photo,a.artifacts,a.image_artifacts)
    else:
        if a.order_id is None or a.amount_rupees is None:p.error('--order-id and --amount-rupees required')
        r=submit(a.db,a.order_id,round(a.amount_rupees*100),a.reason,a.at,a.photo,a.artifacts,a.image_artifacts)
    if a.output:a.output.write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()

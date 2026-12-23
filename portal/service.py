"""Actual inference and human-review workflow; no payment or external platform API."""
import io,json,math,tempfile,threading,uuid
from pathlib import Path
from PIL import Image,ImageOps,UnidentifiedImageError
from claimguard.db import connect
from claimguard.features import build_features
from claimguard.fingerprints import fingerprint_bytes,lookup,store_fingerprint
from claimguard.risk import score_claim
from claimguard.simulate import REASONS,END
from .store import demo_time,event

ARTIFACTS=Path('outputs/phase4')
IMAGE_ARTIFACTS=Path('outputs/augmented')
MAX_UPLOAD=8*1024*1024
_lock=threading.Lock()
_engine=None

def analyze_image(blob):
    if blob is None:return None
    if len(blob)>MAX_UPLOAD:raise ValueError('Image must be 8 MB or smaller.')
    try:
        with Image.open(io.BytesIO(blob)) as raw:
            if raw.format not in ('JPEG','PNG','WEBP'):raise ValueError('Only JPEG, PNG and WebP images are accepted.')
            if raw.width*raw.height>25_000_000:raise ValueError('Image must be 25 megapixels or smaller.')
            raw.verify()
        fp=fingerprint_bytes(blob)
        with Image.open(io.BytesIO(blob)) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB')
            im.thumbnail((1000,1000),Image.Resampling.LANCZOS)
            out=io.BytesIO();im.save(out,format='JPEG',quality=85);preview=out.getvalue()
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError) as e:
        raise ValueError('The uploaded file is not a readable supported image.') from e
    global _engine
    from infer_optimized import ImageSignal
    from optimize_fraudbench import standardize
    # Only temporary bytes for actual local inference. Never persist the raw upload.
    with tempfile.TemporaryDirectory(prefix='claimguard-') as tmp:
        p=Path(tmp)/'upload.bin';p.write_bytes(blob)
        with _lock:
            if _engine is None:_engine=ImageSignal(IMAGE_ARTIFACTS)
            score=float(_engine.score([standardize(p,_engine.spec['quality'])])[0])
            t=float(_engine.spec['threshold'])
    return {'score':score,'threshold':t,'model':_engine.spec['name'],'flag':score>=t,'fingerprint':fp,'preview':preview}

def _snapshot(c,order_id,requested,reason,at,analysis):
    if analysis:
        threshold=json.loads((ARTIFACTS/'duplicate_report.json').read_text())['validation']['threshold']
        matches=lookup(c,analysis['fingerprint'],at,order_id,threshold)
        score=analysis['score'];dup=matches[0]['distance'] if matches else None
    else:matches=[];score=None;dup=None
    features,cust,rest,order=build_features(c,order_id,at,requested,reason,score,dup)
    risk=score_claim(ARTIFACTS/'risk_model.joblib',features)
    flags=[]
    if analysis and analysis['flag']:flags.append('Image provenance concern')
    if matches:flags.append('Similar evidence on an earlier order')
    return {'order_id':order_id,'customer_id':order['customer_id'],'restaurant_id':order['restaurant_id'],
            'submitted_at':at,'requested_paise':requested,'reason':reason,'customer_profile':cust,'restaurant_profile':rest,
            'risk':risk,'image':{'score':score,'model':analysis['model'] if analysis else None,'threshold':analysis['threshold'] if analysis else None,
                                 'image_review_flag':bool(analysis and analysis['flag']),'duplicate_matches':matches[:10]},
            'operator_flags':flags,'warning':'Simulated history and experimental model. Human review required.'}

def _save_evidence(c,cid,analysis,at):
    if not analysis:return None
    eid='E-'+uuid.uuid4().hex[:16]
    store_fingerprint(c,eid,cid,analysis['fingerprint'],at)
    c.execute('INSERT INTO portal_media VALUES (?,?,?)',(eid,analysis['preview'],'image/jpeg'))
    return eid

def _save_analysis(c,cid,eid,at,snapshot):
    c.execute('INSERT INTO portal_analysis_runs(claim_id,evidence_id,analyzed_at,snapshot_json) VALUES (?,?,?,?)',
              (cid,eid,at,json.dumps(snapshot)))

def submit_claim(db,customer_id,order_id,requested,reason,blob=None,source='portal'):
    if reason not in REASONS:raise ValueError('Select a valid complaint reason.')
    c=connect(db,readonly=True)
    try:
        order=c.execute('SELECT * FROM orders WHERE order_id=? AND customer_id=?',(order_id,customer_id)).fetchone()
        if not order:raise LookupError('Order was not found.')
        if not 0<requested<=order['amount_paise']:raise ValueError('Amount must be positive and no more than the order total.')
    finally:c.close()
    analysis=analyze_image(blob)
    c=connect(db)
    try:
        c.execute('BEGIN IMMEDIATE')
        if c.execute('SELECT 1 FROM claims WHERE order_id=? UNION ALL SELECT 1 FROM live_claims WHERE order_id=?',(order_id,order_id)).fetchone():
            raise ValueError('This order already has a refund claim.')
        at=demo_time(c)
        snapshot=_snapshot(c,order_id,requested,reason,at,analysis)
        cid='CG-'+uuid.uuid4().hex[:12].upper()
        c.execute('INSERT INTO live_claims VALUES (?,?,?,?,?,?,?,?)',(cid,order_id,at,requested,reason,snapshot['image']['score'],snapshot['risk']['review_score'],'pending_review'))
        c.execute('INSERT INTO portal_context VALUES (?,?,?)',(cid,json.dumps(snapshot),source))
        eid=_save_evidence(c,cid,analysis,at)
        _save_analysis(c,cid,eid,at,snapshot)
        event(c,cid,'submitted',at,customer_id,'Claim submitted for human review.')
        c.commit()
        return cid
    except Exception:c.rollback();raise
    finally:c.close()

def supplement_claim(db,customer_id,cid,blob):
    if not blob:raise ValueError('Choose an evidence image.')
    c=connect(db,readonly=True)
    try:
        row=c.execute("""SELECT q.*,p.outcome FROM live_claims q JOIN orders o USING(order_id)
                          LEFT JOIN portal_reviews p USING(claim_id) WHERE q.claim_id=? AND o.customer_id=?""",(cid,customer_id)).fetchone()
        if not row:raise LookupError('Claim was not found.')
        if row['outcome']!='needs_evidence':raise ValueError('Additional evidence can only be submitted when requested.')
    finally:c.close()
    analysis=analyze_image(blob)
    c=connect(db)
    try:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute("""SELECT q.*,p.outcome FROM live_claims q LEFT JOIN portal_reviews p USING(claim_id)
                          WHERE q.claim_id=?""",(cid,)).fetchone()
        if not row or row['outcome']!='needs_evidence':raise ValueError('Claim state changed. Refresh and try again.')
        at=demo_time(c)
        snapshot=_snapshot(c,row['order_id'],row['requested_paise'],row['reason'],at,analysis)
        c.execute('UPDATE live_claims SET image_score=?,risk_score=?,status=? WHERE claim_id=?',(analysis['score'],snapshot['risk']['review_score'],'pending_review',cid))
        c.execute('UPDATE portal_context SET snapshot_json=? WHERE claim_id=?',(json.dumps(snapshot),cid))
        c.execute('DELETE FROM portal_reviews WHERE claim_id=?',(cid,))
        eid=_save_evidence(c,cid,analysis,at)
        _save_analysis(c,cid,eid,at,snapshot)
        event(c,cid,'evidence_uploaded',at,customer_id,'Additional image received. Claim returned to review.')
        c.commit()
    except Exception:c.rollback();raise
    finally:c.close()

def decide(db,cid,reviewer,outcome,note,refund=None):
    if outcome not in ('approved','declined','needs_evidence'):raise ValueError('Unknown review action.')
    note=note.strip()
    if not 8<=len(note)<=1500:raise ValueError('Provide a review note of 8–1500 characters.')
    c=connect(db)
    try:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute("""SELECT q.*,p.outcome previous FROM live_claims q LEFT JOIN portal_reviews p USING(claim_id)
                          WHERE q.claim_id=?""",(cid,)).fetchone()
        if not row:raise LookupError('Claim was not found.')
        if row['status']=='reviewed':raise ValueError('This claim is already resolved.')
        if row['previous']=='needs_evidence':raise ValueError('Wait for requested evidence before reviewing.')
        if outcome=='approved':
            if refund is None or not 0<refund<=row['requested_paise']:raise ValueError('Refund must be positive and no more than the requested amount.')
        else:refund=0
        at=demo_time(c)
        c.execute('INSERT INTO portal_reviews VALUES (?,?,?,?,?,?) ON CONFLICT(claim_id) DO UPDATE SET outcome=excluded.outcome,refund_paise=excluded.refund_paise,note=excluded.note,reviewer=excluded.reviewer,reviewed_at=excluded.reviewed_at',(cid,outcome,refund,note,reviewer,at))
        c.execute('UPDATE live_claims SET status=? WHERE claim_id=?',('pending_review' if outcome=='needs_evidence' else 'reviewed',cid))
        event(c,cid,outcome,at,reviewer,note)
        c.commit()
        return outcome
    except Exception:c.rollback();raise
    finally:c.close()

def seed_inbox(db):
    c=connect(db)
    if c.execute("SELECT 1 FROM portal_meta WHERE key='seeded'").fetchone():
        c.close();return
    # Select actual eligible orders deterministically from the synthetic marketplace.
    rows=c.execute("""SELECT o.order_id,o.customer_id,o.amount_paise FROM orders o
         WHERE o.delivered_at<? AND o.customer_id NOT IN ('C03417','C02350')
           AND NOT EXISTS(SELECT 1 FROM claims q WHERE q.order_id=o.order_id)
           AND NOT EXISTS(SELECT 1 FROM live_claims q WHERE q.order_id=o.order_id)
         ORDER BY o.delivered_at DESC LIMIT 6""",(END,)).fetchall()
    c.close()
    for row,reason in zip(rows,['damaged_food','missing_item','late_delivery','wrong_item','other','damaged_food']):
        submit_claim(db,row['customer_id'],row['order_id'],max(100,int(.65*row['amount_paise'])),reason,source='seeded_synthetic_claim')
    c=connect(db);c.execute("INSERT OR IGNORE INTO portal_meta VALUES ('seeded','1')");c.commit();c.close()

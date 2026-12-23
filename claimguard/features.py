"""Point-in-time SQL aggregates used in training and live claim review."""
from pathlib import Path
import argparse,json
import pandas as pd
from .db import connect
from .simulate import DAY,phase,REASONS

BEHAVIOR=['customer_orders_90d','customer_claim_rate_90d','customer_confirmed_fraud_rate',
          'customer_confirmed_valid_rate','customer_pending_prior','customer_tenure_days',
          'restaurant_orders_90d','restaurant_claim_rate_90d','restaurant_confirmed_valid_rate',
          'restaurant_avg_delay_90d','claim_fraction','order_value_rupees','delay_minutes','claim_delay_hours']+['reason_'+r for r in REASONS]
IMAGE=['has_image','image_score']
DUP=['has_duplicate','duplicate_similarity']
ALL=BEHAVIOR+IMAGE+DUP

def profile(c,entity,entity_id,at,exclude_order):
    if entity not in ('customer','restaurant'):raise ValueError('Unknown entity')
    key=entity+'_id';cut=at-90*DAY
    # Dynamic identifier is restricted above, values are bound parameters.
    o=c.execute(f"""SELECT COUNT(*) AS orders, 
          COALESCE(SUM(delivered_at>=?),0) AS orders_90d,
          COALESCE(AVG(CASE WHEN delivered_at>=? THEN (delivered_at-ordered_at)/60.0-promised_minutes END),0) AS avg_delay_90d,
          COALESCE(SUM(amount_paise),0) AS total_paise
        FROM orders WHERE {key}=? AND delivered_at<? AND order_id!=?""",(cut,cut,entity_id,at,exclude_order)).fetchone()
    q=c.execute(f"""SELECT COUNT(*) AS claims,
          COALESCE(SUM(q.submitted_at>=?),0) AS claims_90d,
          COALESCE(SUM(s.outcome='confirmed_fraud'),0) AS fraud_confirmed,
          COALESCE(SUM(s.outcome='confirmed_valid'),0) AS valid_confirmed,
          COALESCE(SUM(s.outcome='inconclusive'),0) AS inconclusive,
          COALESCE(SUM(s.claim_id IS NULL),0) AS pending,
          COALESCE(SUM(s.refund_paise),0) AS refund_paise
        FROM orders o JOIN claims q ON q.order_id=o.order_id 
        LEFT JOIN resolutions s ON s.claim_id=q.claim_id AND s.resolved_at<?
        WHERE o.{key}=? AND q.submitted_at<? AND o.order_id!=?""",(cut,at,entity_id,at,exclude_order)).fetchone()
    portal_enabled=c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='portal_reviews'").fetchone()
    if portal_enabled:
        live=c.execute(f"""SELECT COUNT(*) AS claims, COALESCE(SUM(q.submitted_at>=?),0) AS claims_90d,
              COALESCE(SUM(p.outcome IS NULL OR p.outcome='needs_evidence'),0) AS pending,
              COALESCE(SUM(p.refund_paise),0) AS paid
            FROM orders o JOIN live_claims q ON q.order_id=o.order_id
            LEFT JOIN portal_reviews p ON p.claim_id=q.claim_id AND p.reviewed_at<?
            WHERE o.{key}=? AND q.submitted_at<? AND o.order_id!=?""",(cut,at,entity_id,at,exclude_order)).fetchone()
    else:
        live=c.execute(f"""SELECT COUNT(*) AS claims, COALESCE(SUM(q.submitted_at>=?),0) AS claims_90d, COUNT(*) AS pending, 0 AS paid
            FROM orders o JOIN live_claims q ON q.order_id=o.order_id
            WHERE o.{key}=? AND q.submitted_at<? AND o.order_id!=?""",(cut,entity_id,at,exclude_order)).fetchone()
    result=dict(o)|dict(q)
    result['claims']+=live['claims'];result['claims_90d']+=live['claims_90d'];result['pending']+=live['pending']
    result['refund_paise']+=live['paid']
    # Claims submitted in the 90-day window may belong to orders before that window.
    # Use matched order cohort as denominator for its claim rate.
    cohort=c.execute(f"""SELECT COUNT(*) AS n FROM orders o
        WHERE o.{key}=? AND o.delivered_at>=? AND o.delivered_at<? AND o.order_id!=?
          AND (EXISTS(SELECT 1 FROM claims q WHERE q.order_id=o.order_id AND q.submitted_at<?)
            OR EXISTS(SELECT 1 FROM live_claims q WHERE q.order_id=o.order_id AND q.submitted_at<?))""",
        (entity_id,cut,at,exclude_order,at,at)).fetchone()['n']
    result['claim_orders_90d']=cohort
    # Beta(1,19) smoothing suppresses extreme ratios on tiny histories.
    result['claim_rate_90d']=(cohort+1)/(result['orders_90d']+20)
    # Confirmed fraud / valid rate among adjudications, with conservative smoothing.
    adjudicated=result['fraud_confirmed']+result['valid_confirmed']+result['inconclusive']
    result['confirmed_fraud_rate']=(result['fraud_confirmed']+.5)/(adjudicated+10)
    result['confirmed_valid_rate']=(result['valid_confirmed']+1)/(adjudicated+2)
    result['known_adjudications']=adjudicated
    return result

def build_features(c,order_id,at,requested,reason,image_score,dup_distance):
    o=c.execute("""SELECT o.*, u.joined_at AS customer_joined
                 FROM orders o JOIN customers u USING(customer_id) WHERE order_id=?""",(order_id,)).fetchone()
    if not o:raise ValueError('Unknown order')
    if at<o['delivered_at']:raise ValueError('Claim before delivery')
    if not 0<requested<=o['amount_paise']:raise ValueError('Refund amount outside order amount')
    if reason not in REASONS:raise ValueError('Invalid reason')
    if image_score is not None and not 0<=image_score<=1:raise ValueError('Invalid image score')
    if dup_distance is not None and not 0<=dup_distance<=64:raise ValueError('Invalid duplicate distance')
    cust=profile(c,'customer',o['customer_id'],at,order_id)
    rest=profile(c,'restaurant',o['restaurant_id'],at,order_id)
    features={'customer_orders_90d':cust['orders_90d'],'customer_claim_rate_90d':cust['claim_rate_90d'],
              'customer_confirmed_fraud_rate':cust['confirmed_fraud_rate'],'customer_confirmed_valid_rate':cust['confirmed_valid_rate'],
              'customer_pending_prior':cust['pending'],'customer_tenure_days':(at-o['customer_joined'])/DAY,
              'restaurant_orders_90d':rest['orders_90d'],'restaurant_claim_rate_90d':rest['claim_rate_90d'],
              'restaurant_confirmed_valid_rate':rest['confirmed_valid_rate'],'restaurant_avg_delay_90d':rest['avg_delay_90d'],
              'claim_fraction':requested/o['amount_paise'],'order_value_rupees':o['amount_paise']/100,
              'delay_minutes':(o['delivered_at']-o['ordered_at'])/60-o['promised_minutes'],
              'claim_delay_hours':(at-o['delivered_at'])/3600,
              'has_image':int(image_score is not None),'image_score':.5 if image_score is None else image_score,
              'has_duplicate':int(dup_distance is not None),'duplicate_similarity':0. if dup_distance is None else 1-dup_distance/64}
    features.update({'reason_'+r:int(reason==r) for r in REASONS})
    return {k:features[k] for k in ALL},cust,rest,dict(o)

def extract(db,out):
    c=connect(db,readonly=True)
    rows=c.execute("""SELECT claim_id,order_id,submitted_at,requested_paise,reason,
            simulated_image_score,simulated_duplicate_distance,simulation_gold
        FROM claims ORDER BY submitted_at,claim_id""").fetchall()
    records=[]
    for n,r in enumerate(rows,1):
        f,_,_,_=build_features(c,r['order_id'],r['submitted_at'],r['requested_paise'],r['reason'],r['simulated_image_score'],r['simulated_duplicate_distance'])
        records.append({'claim_id':r['claim_id'],'split':phase(r['submitted_at']),'submitted_at':r['submitted_at'],'target':r['simulation_gold'],**f})
        if n%1000==0:print(f'Point-in-time features {n}/{len(rows)}',flush=True)
    c.close()
    frame=pd.DataFrame(records)
    out.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out,index=False)
    print(frame.groupby('split')['target'].agg(['size','sum']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--db',type=Path,default=Path('outputs/phase4/claimguard.sqlite'))
    p.add_argument('--out',type=Path,default=Path('outputs/phase4/features.csv'))
    a=p.parse_args();extract(a.db,a.out)

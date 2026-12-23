"""Synthetic, point-in-time analytics extracts for the upcoming dashboard."""
import argparse
from pathlib import Path
import pandas as pd
from claimguard.db import connect
from claimguard.features import profile
from claimguard.simulate import END

def main():
    p=argparse.ArgumentParser();p.add_argument('--db',type=Path,default=Path('outputs/phase4/claimguard.sqlite'))
    p.add_argument('--out',type=Path,default=Path('outputs/phase4/analytics'));p.add_argument('--at',type=int,default=END)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    c=connect(a.db,readonly=True)
    monthly=pd.read_sql_query("""WITH o AS (
      SELECT strftime('%Y-%m',delivered_at,'unixepoch') month, COUNT(*) orders, SUM(amount_paise)/100.0 order_value_rupees
      FROM orders WHERE delivered_at<? GROUP BY month
    ), q AS (
      SELECT strftime('%Y-%m',submitted_at,'unixepoch') month, COUNT(*) claims, SUM(requested_paise)/100.0 requested_rupees
      FROM claims WHERE submitted_at<? GROUP BY month
    ), r AS (
      SELECT strftime('%Y-%m',resolved_at,'unixepoch') month,COUNT(*) resolved,
      SUM(outcome='confirmed_fraud') confirmed_fraud,SUM(refund_paise)/100.0 refund_rupees
      FROM resolutions WHERE resolved_at<? GROUP BY month
    )
    SELECT o.*,COALESCE(q.claims,0) claims,COALESCE(q.requested_rupees,0) requested_rupees,
      COALESCE(r.resolved,0) resolved,COALESCE(r.confirmed_fraud,0) confirmed_fraud,COALESCE(r.refund_rupees,0) refund_rupees
    FROM o LEFT JOIN q USING(month) LEFT JOIN r USING(month) ORDER BY month""",c,params=(a.at,a.at,a.at))
    monthly['synthetic']=True;monthly.to_csv(a.out/'monthly_metrics.csv',index=False)
    for entity in ('customer','restaurant'):
        key=entity+'_id';table=entity+'s'
        rows=[{key:r[key],**profile(c,entity,r[key],a.at,''),'as_of':a.at,'synthetic':True}
              for r in c.execute(f'SELECT {key} FROM {table} WHERE joined_at<? ORDER BY {key}',(a.at,)).fetchall()]
        pd.DataFrame(rows).to_csv(a.out/f'{entity}_profiles.csv',index=False)
        print('Exported',len(rows),entity,'profiles')
    c.close()
if __name__=='__main__':main()

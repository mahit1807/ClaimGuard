"""FastAPI server for the local ClaimGuard research application."""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import os
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, File, Form, Cookie, Depends, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from claimguard.db import connect
from claimguard.features import profile
from claimguard.simulate import REASONS,END
from .store import DEFAULT_DB,prepare_db,create_session,session_account,token_digest,demo_time
from .service import submit_claim,supplement_claim,decide,seed_inbox,MAX_UPLOAD

DIST=Path(__file__).parent/'frontend'/'dist'
COOKIE='claimguard_session'

class Login(BaseModel):
    username:str=Field(min_length=1,max_length=80)
    password:str=Field(min_length=1,max_length=128)
class Decision(BaseModel):
    outcome:str
    note:str=Field(min_length=8,max_length=1500)
    refund_paise:int|None=None

def rows(c,sql,args=()):return [dict(r) for r in c.execute(sql,args)]
def db_for(request):return request.app.state.db
def csrf(request:Request):
    if request.headers.get('x-claimguard-client')!='portal':raise HTTPException(403,'Invalid client request.')
def account(request:Request):
    c=connect(db_for(request),readonly=True)
    try:r=session_account(c,request.cookies.get(COOKIE))
    finally:c.close()
    if not r:raise HTTPException(401,'Sign in to continue.')
    return r
def reviewer(user=Depends(account)):
    if user['role']!='reviewer':raise HTTPException(403,'Reviewer access required.')
    return user
def customer(user=Depends(account)):
    if user['role']!='customer':raise HTTPException(403,'Customer access required.')
    return user

def safely(action,*args,**kwargs):
    try:return action(*args,**kwargs)
    except ValueError as e:raise HTTPException(400,str(e)) from e
    except LookupError as e:raise HTTPException(404,str(e)) from e

def read_upload(file):
    if file is None:return None
    try:
        data=file.file.read(MAX_UPLOAD+1)
        if len(data)>MAX_UPLOAD:raise HTTPException(413,'Image must be 8 MB or smaller.')
        if not data:raise HTTPException(400,'Image is empty.')
        return data
    finally:file.file.close()

def live_row(c,cid):
    item=c.execute("""SELECT q.*,o.customer_id,o.restaurant_id,o.amount_paise,o.delivered_at,r.cuisine,
         COALESCE(p.outcome,'pending_review') review_status,p.note review_note,p.refund_paise,p.reviewed_at,
         x.source,x.snapshot_json
      FROM live_claims q JOIN orders o USING(order_id) JOIN restaurants r USING(restaurant_id)
      JOIN portal_context x USING(claim_id) LEFT JOIN portal_reviews p USING(claim_id)
      WHERE q.claim_id=?""",(cid,)).fetchone()
    return dict(item) if item else None

def client_view(c,item,admin=False):
    snap=json.loads(item['snapshot_json'])
    public={k:item[k] for k in ('claim_id','order_id','submitted_at','requested_paise','reason','amount_paise','cuisine','restaurant_id','review_status','review_note','refund_paise','reviewed_at')}
    public['evidence']=rows(c,'''SELECT e.evidence_id,e.created_at FROM image_evidence e JOIN portal_media p USING(evidence_id) WHERE e.claim_id=? ORDER BY e.created_at DESC''',(item['claim_id'],))
    public['events']=rows(c,"SELECT event_type,event_at,actor,note FROM portal_events WHERE claim_id=? ORDER BY event_id",(item['claim_id'],))
    if admin:
        # Historical images can have fingerprints without a stored local preview.
        for match in snap['image']['duplicate_matches']:
            match['preview_available']=bool(c.execute('SELECT 1 FROM portal_media WHERE evidence_id=?',(match['evidence_id'],)).fetchone())
        runs=rows(c,'SELECT run_id,evidence_id,analyzed_at,snapshot_json FROM portal_analysis_runs WHERE claim_id=? ORDER BY run_id DESC',(item['claim_id'],))
        for run in runs:
            saved=json.loads(run.pop('snapshot_json'))
            run.update(image_score=saved['image']['score'],image_model=saved['image'].get('model'),
                       review_score=saved['risk']['review_score'],risk_model=saved['risk']['model'],
                       duplicate_count=len(saved['image']['duplicate_matches']),flags=saved['operator_flags'])
        public.update(customer_id=item['customer_id'],source=item['source'],snapshot=snap,
                      current_status=item['status'],risk_score=item['risk_score'],analysis_history=runs)
    return public

def queue(c,status='all',q='',limit=80,sort='priority'):
    where=[];args=[]
    if status!='all':where.append("COALESCE(p.outcome,'pending_review')=?");args.append(status)
    if q:
        where.append("(q.claim_id LIKE ? OR q.order_id LIKE ? OR o.customer_id LIKE ? OR o.restaurant_id LIKE ?)")
        args.extend([f'%{q}%']*4)
    args.append(limit)
    # Only allow a fixed list of ORDER BY expressions.
    ordering={'priority':'q.risk_score DESC,q.submitted_at DESC','newest':'q.submitted_at DESC'}
    return rows(c,"""SELECT q.claim_id,q.order_id,o.customer_id,o.restaurant_id,r.cuisine,q.submitted_at,q.reason,q.requested_paise,
                         q.risk_score,q.image_score,COALESCE(p.outcome,'pending_review') review_status,x.source,
                         json_extract(x.snapshot_json,'$.risk.priority') priority,
                         json_array_length(json_extract(x.snapshot_json,'$.image.duplicate_matches')) duplicate_count
                       FROM live_claims q JOIN orders o USING(order_id) JOIN restaurants r USING(restaurant_id)
                       JOIN portal_context x USING(claim_id) LEFT JOIN portal_reviews p USING(claim_id)"""
                       +(" WHERE "+" AND ".join(where) if where else "")+
                       " ORDER BY CASE WHEN COALESCE(p.outcome,'pending_review')='pending_review' THEN 0 WHEN p.outcome='needs_evidence' THEN 1 ELSE 2 END,"+ordering[sort]+" LIMIT ?",args)

def create_app(db=DEFAULT_DB,seed_demo=True):
    @asynccontextmanager
    async def lifespan(app):
        prepare_db(app.state.db)
        if seed_demo:seed_inbox(app.state.db)
        yield
    app=FastAPI(title='ClaimGuard Research Portal',version='0.6.0',lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])
    app.state.db=Path(db)
    @app.middleware('http')
    async def secure_headers(request,call_next):
        res=await call_next(request)
        res.headers['X-Content-Type-Options']='nosniff'
        res.headers['Referrer-Policy']='no-referrer'
        res.headers['X-Frame-Options']='DENY'
        if request.url.path.startswith('/api/'):res.headers['Cache-Control']='no-store'
        return res

    @app.get('/api/health')
    def health():return {'status':'ok','mode':'local_research_demo'}
    @app.post('/api/auth/login',dependencies=[Depends(csrf)])
    def login(req:Request,body:Login,res:Response):
        c=connect(db_for(req))
        try:
            token=create_session(c,body.username.strip(),body.password)
            if not token:raise HTTPException(401,'Invalid username or password.')
            u=session_account(c,token)
        finally:c.close()
        res.set_cookie(COOKIE,token,httponly=True,samesite='strict',max_age=8*3600,path='/')
        return u
    @app.post('/api/auth/logout',dependencies=[Depends(csrf)])
    def logout(req:Request,res:Response,user=Depends(account)):
        c=connect(db_for(req))
        c.execute('DELETE FROM portal_sessions WHERE token_hash=?',(token_digest(req.cookies[COOKIE]),));c.commit();c.close()
        res.delete_cookie(COOKIE,path='/');return {'ok':True}
    @app.get('/api/me')
    def me(user=Depends(account)):return user

    @app.get('/api/customer/orders')
    def customer_orders(req:Request,user=Depends(customer)):
        c=connect(db_for(req),readonly=True)
        try:
            at=demo_time(c)
            data=rows(c,"""SELECT o.order_id,o.restaurant_id,r.cuisine,o.delivered_at,o.amount_paise,
              COALESCE(q.claim_id,h.claim_id) claim_id,
              CASE WHEN q.claim_id IS NOT NULL THEN COALESCE(p.outcome,'pending_review')
                   WHEN h.claim_id IS NOT NULL THEN CASE WHEN s.resolved_at IS NULL THEN 'historical_pending' WHEN s.refund_paise>0 THEN 'historical_refunded' ELSE 'historical_closed' END
                   ELSE NULL END claim_status
              FROM orders o JOIN restaurants r USING(restaurant_id)
              LEFT JOIN live_claims q USING(order_id) LEFT JOIN portal_reviews p ON p.claim_id=q.claim_id
              LEFT JOIN claims h USING(order_id) LEFT JOIN resolutions s ON s.claim_id=h.claim_id AND s.resolved_at<?
              WHERE o.customer_id=? AND o.delivered_at<? ORDER BY o.delivered_at DESC""",(at,user['customer_id'],at))
            return {'orders':data,'as_of':at}
        finally:c.close()

    @app.get('/api/customer/claims')
    def customer_claims(req:Request,user=Depends(customer)):
        c=connect(db_for(req),readonly=True)
        try:
            at=demo_time(c)
            live=rows(c,"""SELECT q.claim_id,q.order_id,q.submitted_at,q.requested_paise,q.reason,
                     COALESCE(p.outcome,'pending_review') review_status,p.refund_paise,p.note review_note,
                     r.cuisine,'live' source
                     FROM live_claims q JOIN orders o USING(order_id) JOIN restaurants r USING(restaurant_id)
                     LEFT JOIN portal_reviews p USING(claim_id) WHERE o.customer_id=?""",(user['customer_id'],))
            old=rows(c,"""SELECT q.claim_id,q.order_id,q.submitted_at,q.requested_paise,q.reason,
                       CASE WHEN s.resolved_at IS NULL THEN 'historical_pending' WHEN s.refund_paise>0 THEN 'historical_refunded' ELSE 'historical_closed' END review_status,
                       s.refund_paise,NULL review_note,r.cuisine,'history' source
                       FROM claims q JOIN orders o USING(order_id) JOIN restaurants r USING(restaurant_id)
                       LEFT JOIN resolutions s ON s.claim_id=q.claim_id AND s.resolved_at<?
                       WHERE o.customer_id=? AND q.submitted_at<?""",(at,user['customer_id'],at))
            return sorted(live+old,key=lambda x:x['submitted_at'],reverse=True)
        finally:c.close()

    @app.get('/api/customer/claims/{cid}')
    def customer_detail(req:Request,cid:str,user=Depends(customer)):
        c=connect(db_for(req),readonly=True)
        try:
            item=live_row(c,cid)
            if not item or item['customer_id']!=user['customer_id']:raise HTTPException(404,'Claim not found.')
            return client_view(c,item)
        finally:c.close()

    @app.post('/api/customer/claims',dependencies=[Depends(csrf)],status_code=201)
    def submit(req:Request,order_id:str=Form(...),requested_paise:int=Form(...),reason:str=Form(...),image:UploadFile|None=File(None),user=Depends(customer)):
        cid=safely(submit_claim,db_for(req),user['customer_id'],order_id,requested_paise,reason,read_upload(image))
        return {'claim_id':cid,'status':'pending_review'}
    @app.post('/api/customer/claims/{cid}/evidence',dependencies=[Depends(csrf)])
    def evidence(req:Request,cid:str,image:UploadFile=File(...),user=Depends(customer)):
        safely(supplement_claim,db_for(req),user['customer_id'],cid,read_upload(image))
        return {'claim_id':cid,'status':'pending_review'}

    @app.get('/api/admin/dashboard')
    def dashboard(req:Request,user=Depends(reviewer)):
        c=connect(db_for(req),readonly=True)
        try:
            at=demo_time(c)
            counts=dict(c.execute("""SELECT (SELECT COUNT(*) FROM orders WHERE delivered_at<?) orders,
              (SELECT COUNT(*) FROM customers) customers,(SELECT COUNT(*) FROM restaurants) restaurants,
              (SELECT COUNT(*) FROM claims WHERE submitted_at<?) historical_claims,
              (SELECT COUNT(*) FROM live_claims) live_claims,
              (SELECT COUNT(*) FROM live_claims WHERE status='pending_review') awaiting,
              (SELECT COUNT(*) FROM portal_reviews WHERE outcome='needs_evidence') needs_evidence,
              (SELECT COUNT(*) FROM portal_reviews WHERE outcome='approved') approved,
              (SELECT COUNT(*) FROM portal_reviews WHERE outcome='declined') declined,
              (SELECT COALESCE(SUM(refund_paise),0) FROM portal_reviews WHERE outcome='approved') demo_refund_paise,
              (SELECT COALESCE(SUM(refund_paise),0) FROM resolutions WHERE resolved_at<?) historical_refund_paise""",(at,at,at)).fetchone())
            monthly=rows(c,"""WITH o AS (SELECT strftime('%Y-%m',delivered_at,'unixepoch') month,COUNT(*) orders FROM orders WHERE delivered_at<? GROUP BY month),
               q AS (SELECT strftime('%Y-%m',submitted_at,'unixepoch') month,COUNT(*) claims FROM claims WHERE submitted_at<? GROUP BY month)
               SELECT o.month,o.orders,COALESCE(q.claims,0) claims FROM o LEFT JOIN q USING(month) ORDER BY month""",(at,at))
            return {'counts':counts,'monthly':monthly,'queue':queue(c,limit=8,sort='newest'),'as_of':at,'synthetic':True}
        finally:c.close()

    @app.get('/api/admin/claims')
    def admin_claims(req:Request,status:str='all',q:str=Query('',max_length=100),limit:int=Query(80,ge=1,le=200),sort:str='priority',user=Depends(reviewer)):
        if status not in ('all','pending_review','needs_evidence','approved','declined'):raise HTTPException(400,'Unknown status.')
        if sort not in ('priority','newest'):raise HTTPException(400,'Unknown ordering.')
        c=connect(db_for(req),readonly=True)
        try:return queue(c,status,q,limit,sort)
        finally:c.close()

    @app.get('/api/admin/claims/{cid}')
    def admin_detail(req:Request,cid:str,user=Depends(reviewer)):
        c=connect(db_for(req),readonly=True)
        try:
            item=live_row(c,cid)
            if not item:raise HTTPException(404,'Claim not found.')
            return client_view(c,item,admin=True)
        finally:c.close()

    @app.post('/api/admin/claims/{cid}/decision',dependencies=[Depends(csrf)])
    def admin_decide(req:Request,cid:str,body:Decision,user=Depends(reviewer)):
        state=safely(decide,db_for(req),cid,user['username'],body.outcome,body.note,body.refund_paise)
        return {'claim_id':cid,'status':state}

    @app.get('/api/evidence/{eid}')
    def media(req:Request,eid:str,user=Depends(account)):
        c=connect(db_for(req),readonly=True)
        try:
            r=c.execute("""SELECT p.preview,p.content_type,o.customer_id FROM portal_media p JOIN image_evidence e USING(evidence_id)
                            JOIN live_claims q USING(claim_id) JOIN orders o USING(order_id) WHERE p.evidence_id=?""",(eid,)).fetchone()
            if not r or (user['role']=='customer' and r['customer_id']!=user['customer_id']):raise HTTPException(404,'Evidence not found.')
            return Response(content=r['preview'],media_type=r['content_type'],headers={'Cache-Control':'no-store'})
        finally:c.close()

    @app.get('/api/admin/profiles/{kind}')
    def profiles(req:Request,kind:str,q:str=Query('',max_length=100),page:int=Query(1,ge=1,le=1000),user=Depends(reviewer)):
        if kind not in ('customer','restaurant'):raise HTTPException(400,'Unknown profile type.')
        c=connect(db_for(req),readonly=True)
        try:
            key=kind+'_id';table=kind+'s';at=demo_time(c)
            n=c.execute(f'SELECT COUNT(*) FROM {table} WHERE {key} LIKE ?',(f'%{q}%',)).fetchone()[0]
            ids=rows(c,f'SELECT * FROM {table} WHERE {key} LIKE ? ORDER BY {key} LIMIT 25 OFFSET ?',(f'%{q}%',(page-1)*25))
            return {'items':[r|profile(c,kind,r[key],at,'') for r in ids],'total':n,'page':page,'page_size':25}
        finally:c.close()

    @app.get('/api/admin/profiles/{kind}/{eid}')
    def profile_detail(req:Request,kind:str,eid:str,user=Depends(reviewer)):
        if kind not in ('customer','restaurant'):raise HTTPException(400,'Unknown profile type.')
        c=connect(db_for(req),readonly=True)
        try:
            k=kind+'_id';table=kind+'s';r=c.execute(f'SELECT * FROM {table} WHERE {k}=?',(eid,)).fetchone()
            if not r:raise HTTPException(404,'Profile not found.')
            at=demo_time(c)
            recent=rows(c,f"""SELECT o.order_id,o.customer_id,o.restaurant_id,o.delivered_at,o.amount_paise,r.cuisine
                         FROM orders o JOIN restaurants r USING(restaurant_id) WHERE o.{k}=? AND delivered_at<? ORDER BY delivered_at DESC LIMIT 15""",(eid,at))
            return {'identity':dict(r),'profile':profile(c,kind,eid,at,''),'recent_orders':recent}
        finally:c.close()
    @app.get('/api/admin/models')
    def models(user=Depends(reviewer)):
        def load(p):return json.loads(Path(p).read_text())
        return {'risk':load('outputs/phase4/risk_metrics.json'),'duplicates':load('outputs/phase4/duplicate_report.json'),
                'augmented':load('outputs/augmented/metrics.json'),'cross_category':load('outputs/augmented/cross_category_test.json'),
                'phase6':load('outputs/phase6/image/metrics.json') if Path('outputs/phase6/image/metrics.json').exists() else None,
                'fresh_holdout':load('outputs/phase6/image/fresh_category_holdout.json') if Path('outputs/phase6/image/fresh_category_holdout.json').exists() else None}

    if (DIST/'assets').is_dir():app.mount('/assets',StaticFiles(directory=DIST/'assets'),name='assets')
    FAVICON_SVG='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#345fd8"/><path d="M16 5.5l8 3.2v6.6c0 5-3.4 9.5-8 11.2-4.6-1.7-8-6.2-8-11.2V8.7l8-3.2z" fill="none" stroke="#fff" stroke-width="2" stroke-linejoin="round"/><path d="M12.5 16l2.4 2.4 4.8-5" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    @app.get('/favicon.ico',include_in_schema=False)
    def favicon():
        return Response(content=FAVICON_SVG,media_type='image/svg+xml',headers={'Cache-Control':'public, max-age=86400'})
    @app.get('/',include_in_schema=False)
    def home():
        if not (DIST/'index.html').exists():raise HTTPException(503,'Frontend is not built. See README.')
        return FileResponse(DIST/'index.html')
    return app

app=create_app(Path(os.environ.get('CLAIMGUARD_DB',str(DEFAULT_DB))))

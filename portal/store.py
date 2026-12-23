"""Private local workspace storage, demo accounts, and review audit tables."""
import hashlib,hmac,json,secrets,shutil,time
from pathlib import Path
from claimguard.db import connect
from claimguard.simulate import END

SEED_DB=Path('outputs/phase4/claimguard.sqlite')
DEFAULT_DB=Path('outputs/portal/claimguard_web.sqlite')
PASSWORD='ClaimGuard!2026'
DEMO_USERS=[('reviewer','reviewer',None,'Review analyst'),('customer1','customer','C03417','Demo customer 1'),('customer2','customer','C02350','Demo customer 2')]
TABLES="""
CREATE TABLE IF NOT EXISTS portal_accounts(
 username TEXT PRIMARY KEY, role TEXT CHECK(role IN ('reviewer','customer')) NOT NULL,
 customer_id TEXT REFERENCES customers, display_name TEXT NOT NULL,
 salt TEXT NOT NULL,password_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS portal_sessions(
 token_hash TEXT PRIMARY KEY, username TEXT NOT NULL REFERENCES portal_accounts,
 expires_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS portal_context(
 claim_id TEXT PRIMARY KEY REFERENCES live_claims,
 snapshot_json TEXT NOT NULL, source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS portal_reviews(
 claim_id TEXT PRIMARY KEY REFERENCES live_claims,
 outcome TEXT NOT NULL CHECK(outcome IN ('approved','declined','needs_evidence')),
 refund_paise INTEGER NOT NULL CHECK(refund_paise>=0),
 note TEXT NOT NULL, reviewer TEXT NOT NULL, reviewed_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS portal_events(
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT NOT NULL REFERENCES live_claims,
 event_type TEXT NOT NULL, event_at INTEGER NOT NULL, actor TEXT NOT NULL,
 note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS portal_media(
 evidence_id TEXT PRIMARY KEY REFERENCES image_evidence,
 preview BLOB NOT NULL, content_type TEXT NOT NULL CHECK(content_type='image/jpeg')
);
CREATE TABLE IF NOT EXISTS portal_analysis_runs(
 run_id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT NOT NULL REFERENCES live_claims,
 evidence_id TEXT REFERENCES image_evidence, analyzed_at INTEGER NOT NULL,
 snapshot_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_analysis_claim ON portal_analysis_runs(claim_id,run_id);
CREATE TABLE IF NOT EXISTS portal_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_portal_events_claim ON portal_events(claim_id,event_at);
CREATE INDEX IF NOT EXISTS ix_portal_reviews_outcome ON portal_reviews(outcome,reviewed_at);
"""
def digest_password(password,salt):
    return hashlib.pbkdf2_hmac('sha256',password.encode(),bytes.fromhex(salt),160000).hex()
def token_digest(token):return hashlib.sha256(token.encode()).hexdigest()

def prepare_db(path=DEFAULT_DB,seed=SEED_DB):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():shutil.copy2(seed,path)
    c=connect(path)
    c.executescript(TABLES)
    # Migration from Phase 5: preserve the latest surviving snapshot only. Earlier
    # overwritten snapshots cannot be reconstructed and are not fabricated.
    c.execute("""INSERT INTO portal_analysis_runs(claim_id,evidence_id,analyzed_at,snapshot_json)
        SELECT x.claim_id,
        (SELECT e.evidence_id FROM image_evidence e WHERE e.claim_id=x.claim_id ORDER BY e.created_at DESC LIMIT 1),
        COALESCE(json_extract(x.snapshot_json,'$.submitted_at'),q.submitted_at),x.snapshot_json
        FROM portal_context x JOIN live_claims q USING(claim_id)
        WHERE NOT EXISTS (SELECT 1 FROM portal_analysis_runs a WHERE a.claim_id=x.claim_id)""")
    for u,role,cid,display in DEMO_USERS:
        if not c.execute('SELECT 1 FROM portal_accounts WHERE username=?',(u,)).fetchone():
            salt=secrets.token_hex(16)
            c.execute('INSERT INTO portal_accounts VALUES (?,?,?,?,?,?)',(u,role,cid,display,salt,digest_password(PASSWORD,salt)))
    c.commit();c.close()

def create_session(c,username,password):
    row=c.execute('SELECT * FROM portal_accounts WHERE username=?',(username,)).fetchone()
    # Equal work for unknown accounts, no disclosure of account existence.
    salt=row['salt'] if row else '00'*16
    matched=hmac.compare_digest(digest_password(password,salt),row['password_hash'] if row else '0'*64)
    if not row or not matched:return None
    token=secrets.token_urlsafe(32);now=int(time.time())
    c.execute('DELETE FROM portal_sessions WHERE expires_at<?',(now,))
    c.execute('INSERT INTO portal_sessions VALUES (?,?,?)',(token_digest(token),username,now+8*3600));c.commit()
    return token

def session_account(c,token):
    if not token:return None
    row=c.execute('SELECT a.username,a.role,a.customer_id,a.display_name FROM portal_sessions s JOIN portal_accounts a USING(username) WHERE s.token_hash=? AND s.expires_at>?',(token_digest(token),int(time.time()))).fetchone()
    return dict(row) if row else None

def demo_time(c):
    latest=c.execute("""SELECT MAX(t) FROM (
        SELECT COALESCE(MAX(submitted_at),0) t FROM live_claims
        UNION ALL SELECT COALESCE(MAX(event_at),0) FROM portal_events
    )""").fetchone()[0]
    return max(END+86400,int(latest or 0)+1)

def event(c,cid,kind,at,actor,note):
    c.execute('INSERT INTO portal_events(claim_id,event_type,event_at,actor,note) VALUES (?,?,?,?,?)',(cid,kind,at,actor,note))

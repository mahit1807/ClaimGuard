"""Local research database. All seeded histories are synthetic."""
import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE customers (
 customer_id TEXT PRIMARY KEY, joined_at INTEGER NOT NULL
);
CREATE TABLE restaurants (
 restaurant_id TEXT PRIMARY KEY, cuisine TEXT NOT NULL, joined_at INTEGER NOT NULL
);
CREATE TABLE orders (
 order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers,
 restaurant_id TEXT NOT NULL REFERENCES restaurants, ordered_at INTEGER NOT NULL,
 delivered_at INTEGER NOT NULL CHECK(delivered_at>=ordered_at),
 amount_paise INTEGER NOT NULL CHECK(amount_paise>0),
 promised_minutes INTEGER NOT NULL CHECK(promised_minutes>0)
);
CREATE TABLE claims (
 claim_id TEXT PRIMARY KEY, order_id TEXT NOT NULL UNIQUE REFERENCES orders,
 submitted_at INTEGER NOT NULL, requested_paise INTEGER NOT NULL CHECK(requested_paise>0),
 reason TEXT NOT NULL CHECK(reason IN ('damaged_food','missing_item','wrong_item','late_delivery','other')),
 evidence_kind TEXT NOT NULL CHECK(evidence_kind IN ('none','genuine','ai_altered')),
 simulated_image_score REAL CHECK(simulated_image_score BETWEEN 0 AND 1),
 simulated_duplicate_distance INTEGER CHECK(simulated_duplicate_distance BETWEEN 0 AND 64),
 simulated_duplicate_claim TEXT REFERENCES claims,
 simulation_gold INTEGER NOT NULL CHECK(simulation_gold IN (0,1)),
 CHECK((evidence_kind='none')=(simulated_image_score IS NULL))
);
CREATE TABLE resolutions (
 claim_id TEXT PRIMARY KEY REFERENCES claims, resolved_at INTEGER NOT NULL,
 outcome TEXT NOT NULL CHECK(outcome IN ('confirmed_fraud','confirmed_valid','inconclusive')),
 refund_paise INTEGER NOT NULL CHECK(refund_paise>=0)
);
CREATE TABLE live_claims (
 claim_id TEXT PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders,
 submitted_at INTEGER NOT NULL, requested_paise INTEGER NOT NULL CHECK(requested_paise>0),
 reason TEXT NOT NULL, image_score REAL, risk_score REAL NOT NULL CHECK(risk_score BETWEEN 0 AND 1),
 status TEXT NOT NULL DEFAULT 'pending_review' CHECK(status IN ('pending_review','reviewed')),
 UNIQUE(order_id,claim_id)
);
CREATE TABLE image_evidence (
 evidence_id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES live_claims,
 sha256 TEXT NOT NULL, pixel_sha256 TEXT NOT NULL, signatures_json TEXT NOT NULL,
 created_at INTEGER NOT NULL
);
CREATE INDEX ix_orders_customer_time ON orders(customer_id,delivered_at);
CREATE INDEX ix_orders_restaurant_time ON orders(restaurant_id,delivered_at);
CREATE INDEX ix_claims_time ON claims(submitted_at);
CREATE INDEX ix_resolutions_time ON resolutions(resolved_at);
CREATE INDEX ix_live_claims_order ON live_claims(order_id,submitted_at);
CREATE INDEX ix_evidence_sha ON image_evidence(sha256);
CREATE INDEX ix_evidence_pixel ON image_evidence(pixel_sha256);
"""

def connect(path, readonly=False):
    path=Path(path)
    if readonly:
        c=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    else:
        c=sqlite3.connect(path)
    c.row_factory=sqlite3.Row
    c.execute('PRAGMA foreign_keys=ON')
    return c

def initialize(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(f'Database {path} already exists; use a new output path.')
    conn=connect(path)
    conn.executescript(SCHEMA)
    return conn

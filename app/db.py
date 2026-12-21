"""SQLite storage: sales data, runs, audit trail, approvals, memory, outbox."""
import contextlib
import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sales (
    month  TEXT NOT NULL,
    region TEXT NOT NULL,
    amount INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    goal         TEXT NOT NULL,          -- PII-masked
    status       TEXT NOT NULL,
    state_json   TEXT,
    final_answer TEXT,
    tokens_used  INTEGER DEFAULT 0,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_steps (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    timestamp    TEXT NOT NULL,
    step         INTEGER NOT NULL,
    thought      TEXT,
    action       TEXT,
    action_input TEXT,
    observation  TEXT,
    tokens       INTEGER DEFAULT 0,
    status       TEXT
);
CREATE TABLE IF NOT EXISTS pending_actions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL,
    tool       TEXT NOT NULL,
    args_json  TEXT NOT NULL,
    risk       TEXT NOT NULL,
    status     TEXT NOT NULL,            -- pending | approved | rejected | executing | executed | failed
    created_at REAL NOT NULL,
    decided_at REAL,
    decided_by TEXT,
    result     TEXT
);
CREATE TABLE IF NOT EXISTS blocked_events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    run_id  TEXT,
    stage   TEXT NOT NULL,               -- input | output | tool_output
    reason  TEXT NOT NULL,
    snippet TEXT
);
CREATE TABLE IF NOT EXISTS memories (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT NOT NULL,
    run_id         TEXT,
    fact           TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    created_at     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    run_id  TEXT,
    to_addr TEXT NOT NULL,
    subject TEXT,
    body    TEXT,
    sent    INTEGER NOT NULL             -- 0 = draft, 1 = (mock) sent
);
CREATE TABLE IF NOT EXISTS crm_updates (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL,
    run_id   TEXT,
    customer TEXT,
    field    TEXT,
    value    TEXT
);
CREATE TABLE IF NOT EXISTS notifications (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    run_id  TEXT,
    message TEXT
);
"""

SEED_SALES = {
    "January": [(150000, "North"), (120000, "South"), (90000, "East"), (50000, "West")],
    "February": [(170000, "North"), (130000, "South"), (100000, "East"), (55000, "West")],
    "March": [(200000, "North"), (150000, "South"), (90000, "East"), (42000, "West")],   # total 482000
    "April": [(210000, "North"), (160000, "South"), (95000, "East"), (45000, "West")],   # total 510000
    "May": [(220000, "North"), (165000, "South"), (100000, "East"), (45000, "West")],
    "June": [(205000, "North"), (155000, "South"), (95000, "East"), (43000, "West")],
}


@contextlib.contextmanager
def conn():
    c = sqlite3.connect(config.DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


@contextlib.contextmanager
def readonly_conn():
    """Separate READ-ONLY connection used by query_sales (cannot write even if SQL were wrong)."""
    uri = Path(config.DB_PATH).resolve().as_uri() + "?mode=ro"
    c = sqlite3.connect(uri, uri=True, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA query_only = ON")
    try:
        yield c
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)
        if c.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == 0:
            for month, rows in SEED_SALES.items():
                c.executemany(
                    "INSERT INTO sales(month, region, amount) VALUES (?,?,?)",
                    [(month, region, amt) for amt, region in rows],
                )


def execute(sql, params=()):
    with conn() as c:
        cur = c.execute(sql, params)
        return cur.lastrowid


def query(sql, params=()):
    with conn() as c:
        return [dict(r) for r in c.execute(sql, params).fetchall()]


def query_one(sql, params=()):
    rows = query(sql, params)
    return rows[0] if rows else None

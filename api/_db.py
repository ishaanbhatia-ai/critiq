"""
Database layer (Postgres). On Vercel, adding a Neon database from the Storage tab
sets DATABASE_URL for you. The table is created on first use.
"""

import json
import os

import psycopg
from psycopg.rows import dict_row

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    id            SERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    student       TEXT NOT NULL,
    batch         TEXT,
    title         TEXT,
    subject       TEXT NOT NULL,
    brief         TEXT,
    thumb         TEXT,
    model         TEXT,
    ai_report     JSONB NOT NULL,
    ai_percent    REAL,
    ai_grade      TEXT,
    latency_ms    INTEGER,
    status        TEXT NOT NULL DEFAULT 'draft',
    final_scores  JSONB,
    final_percent REAL,
    final_grade   TEXT,
    overrides     INTEGER,
    reviewer      TEXT,
    comment       TEXT,
    decided_at    TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS usage_events (      -- one row per AI grading, for rate limits
    ip  TEXT NOT NULL,
    at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS usage_events_at ON usage_events(at);
"""

_ready = False


def db_url():
    return os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")


def connect():
    global _ready
    url = db_url()
    if not url:
        raise RuntimeError("No database configured. Add a Postgres (Neon) database in Vercel → Storage.")
    conn = psycopg.connect(url, row_factory=dict_row, autocommit=True)
    if not _ready:
        conn.execute(SCHEMA)
        _ready = True
    return conn


def insert_submission(s: dict) -> int:
    with connect() as c:
        row = c.execute(
            """INSERT INTO submissions (student, batch, title, subject, brief, thumb, model,
                                         ai_report, ai_percent, ai_grade, latency_ms)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
            (s["student"], s.get("batch"), s.get("title"), s["subject"], s.get("brief"), s.get("thumb"),
             s["report"]["model"], json.dumps(s["report"]), s["report"]["percent"], s["report"]["grade"],
             s["report"]["latency_ms"]),
        ).fetchone()
        return row["id"]


LIST_COLS = """id, created_at, student, batch, title, subject, model, ai_percent, ai_grade, latency_ms,
               status, final_percent, final_grade, overrides, reviewer, decided_at,
               jsonb_array_length(ai_report->'needs_faculty') AS flagged"""


def list_submissions(status: str | None = None, limit: int = 100):
    with connect() as c:
        if status:
            return c.execute(f"SELECT {LIST_COLS} FROM submissions WHERE status=%s ORDER BY id DESC LIMIT %s",
                             (status, limit)).fetchall()
        return c.execute(f"SELECT {LIST_COLS} FROM submissions ORDER BY id DESC LIMIT %s", (limit,)).fetchall()


def get_submission(sid: int):
    with connect() as c:
        return c.execute("SELECT * FROM submissions WHERE id=%s", (sid,)).fetchone()


def save_decision(sid: int, d: dict):
    with connect() as c:
        c.execute(
            """UPDATE submissions SET status=%s, final_scores=%s, final_percent=%s, final_grade=%s,
                      overrides=%s, reviewer=%s, comment=%s, decided_at=now() WHERE id=%s""",
            (d["status"], json.dumps(d["final_scores"]), d["final_percent"], d["final_grade"],
             d["overrides"], d.get("reviewer"), d.get("comment"), sid),
        )


def stats():
    with connect() as c:
        totals = c.execute("""
            SELECT count(*) AS total,
                   count(*) FILTER (WHERE status='draft')    AS awaiting,
                   count(*) FILTER (WHERE status='released') AS released,
                   count(*) FILTER (WHERE status='returned') AS returned,
                   coalesce(avg(latency_ms),0)               AS avg_latency_ms,
                   coalesce(avg(jsonb_array_length(ai_report->'needs_faculty')),0) AS avg_flagged
            FROM submissions""").fetchone()
        by_subject = c.execute("""
            SELECT subject, count(*) AS n, avg(ai_percent) AS ai_avg, avg(final_percent) AS final_avg
            FROM submissions GROUP BY subject ORDER BY n DESC""").fetchall()
        decided = c.execute("""
            SELECT id, subject, ai_report, final_scores, decided_at FROM submissions
            WHERE status='released' AND final_scores IS NOT NULL
            ORDER BY decided_at""").fetchall()
        daily = c.execute("""
            SELECT to_char(date_trunc('day', created_at), 'YYYY-MM-DD') AS day, count(*) AS n
            FROM submissions WHERE created_at > now() - interval '14 days'
            GROUP BY 1 ORDER BY 1""").fetchall()
        feed = c.execute("""
            SELECT id, student, subject, status, ai_grade, final_grade, created_at, decided_at
            FROM submissions ORDER BY greatest(created_at, coalesce(decided_at, created_at)) DESC LIMIT 12""").fetchall()

    # agreement: compare the AI's score with the faculty's final score, criterion by criterion
    pairs, trend = [], []
    for row in decided:
        ai = {c["criterion"]: c["score"] for c in row["ai_report"]["criteria"]}
        fin = row["final_scores"] or {}
        sub_pairs = [(ai[k], int(v)) for k, v in fin.items() if k in ai]
        pairs += sub_pairs
        if pairs:
            trend.append({"id": row["id"],
                          "exact": round(100 * sum(a == b for a, b in pairs) / len(pairs), 1)})
    n = len(pairs)
    agreement = {
        "pairs": n,
        "exact": round(100 * sum(a == b for a, b in pairs) / n, 1) if n else None,
        "within1": round(100 * sum(abs(a - b) <= 1 for a, b in pairs) / n, 1) if n else None,
        "mae": round(sum(abs(a - b) for a, b in pairs) / n, 2) if n else None,
        "override_rate": round(100 * sum(a != b for a, b in pairs) / n, 1) if n else None,
    }
    return {"totals": totals, "by_subject": by_subject, "agreement": agreement,
            "trend": trend[-30:], "daily": daily, "feed": feed}


def usage(ip: str) -> dict:
    """Gradings in the last hour from this IP, and in the last 24 h from everyone."""
    with connect() as c:
        return c.execute("""SELECT count(*) FILTER (WHERE ip=%s AND at > now() - interval '1 hour') AS ip_hour,
                                   count(*) FILTER (WHERE at > now() - interval '24 hours') AS day
                            FROM usage_events WHERE at > now() - interval '24 hours'""", (ip,)).fetchone()


def record_usage(ip: str):
    with connect() as c:
        c.execute("INSERT INTO usage_events(ip) VALUES (%s)", (ip,))
        c.execute("DELETE FROM usage_events WHERE at < now() - interval '3 days'")

"""
Long-term memory (Level 3): a job application tracker in SQLite.

KEY IDEA: `messages` dies when the run ends. A database file survives, so the next run can
ask "what did I apply to?". The model is not shown the table automatically; it calls
list_applications when it needs it (agentic recall: cheaper than stuffing every prompt).

Writes are IDEMPOTENT: UNIQUE(company, role) + upsert, so a retried call never makes a duplicate.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime

from .job_tools import WRITE_DIR
from .tools import tool

DB_PATH = WRITE_DIR / "copilot.db"      # inside output/: the agent may only write there (sandbox)
STATUSES = ("interested", "applied", "interview", "offer", "rejected")

SCHEMA = """CREATE TABLE IF NOT EXISTS applications (
    id         INTEGER PRIMARY KEY,
    company    TEXT NOT NULL COLLATE NOCASE,   -- 'sarvam ai' and 'Sarvam AI' are the same company
    role       TEXT NOT NULL COLLATE NOCASE,
    status     TEXT NOT NULL,
    url        TEXT NOT NULL DEFAULT '',
    notes      TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE (company, role)                     -- one row per application, enforced by the database
)"""

UPSERT = """INSERT INTO applications (company, role, status, url, notes, updated_at)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (company, role) DO UPDATE SET
    status     = excluded.status,
    url        = COALESCE(NULLIF(excluded.url, ''), url),       -- an empty value keeps the old one
    notes      = COALESCE(NULLIF(excluded.notes, ''), notes),
    updated_at = excluded.updated_at"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute(SCHEMA)
    return db


@tool
def track_application(company: str, role: str, status: str, url: str = "", notes: str = "") -> str:
    """Save or update a job application, so it is remembered in future runs.
    Calling it again for the same company and role updates that application; it never makes a duplicate.

    Args:
        company: company name, e.g. 'Sarvam AI'
        role: job title, e.g. 'AI Engineer'
        status: one of interested, applied, interview, offer, rejected
        url: link to the job posting, if known
        notes: short notes such as next step or interview date
    """
    company, role, status = company.strip(), role.strip(), status.strip().lower()
    if status not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    if not company or not role:
        raise ValueError("company and role must not be empty")
    with closing(_connect()) as db, db:          # second `db`: commit on success, roll back on error
        old = db.execute("SELECT status FROM applications WHERE company = ? AND role = ?", (company, role)).fetchone()
        db.execute(UPSERT, (company, role, status, url.strip(), notes.strip(), datetime.now().isoformat(timespec="seconds")))
    change = "new" if old is None else f"updated, was {old[0]}"
    return f"Saved: {company} / {role} -> {status} ({change})"


@tool
def list_applications(status: str = "") -> str:
    """List the user's tracked job applications from earlier runs, newest first.

    Args:
        status: only this status (interested, applied, interview, offer, rejected); empty for all
    """
    status = status.strip().lower()
    if status and status not in STATUSES:
        raise ValueError(f"status must be empty or one of {', '.join(STATUSES)}")
    query = "SELECT company, role, status, url, notes, updated_at FROM applications"
    with closing(_connect()) as db:
        rows = db.execute(query + (" WHERE status = ?" if status else "") + " ORDER BY updated_at DESC, id DESC",
                          (status,) if status else ()).fetchall()
    if not rows:
        return "No applications tracked yet." if not status else f"No applications with status '{status}'."
    return "\n".join(f"- {c} / {r}: {s} (updated {u})" + (f" | {url}" if url else "") + (f" | {n}" if n else "")
                     for c, r, s, url, n, u in rows)


TRACKER_TOOLS = [track_application, list_applications]

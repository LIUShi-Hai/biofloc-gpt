"""
SQLite persistence for user accounts + chat history.

The database lives at `<project-root>/biofloc_advisor.db`. Tables are
created idempotently via `init_db()`, which is called once at FastAPI
startup. Schema:

    users           — email + bcrypt hash
    auth_sessions   — opaque cookie token -> user_id, with expiry
    conversations   — one row per persisted chat (user, mode, title, state)
    messages        — one row per turn (user or assistant content)

Connections are created per-request rather than pooled: SQLite's default
locking model is fine for the prototype's expected concurrency (a few
users at a time). Each helper function in this module opens its own
connection via `_connect()` and closes it on the way out.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterator
from contextlib import contextmanager


# Database file sits at project root so it doesn't get clobbered by a
# webapp/ rebuild. Created on first init_db() call.
_DB_PATH = Path(__file__).resolve().parent.parent / "biofloc_advisor.db"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT UNIQUE NOT NULL COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token       TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mode          TEXT NOT NULL,
    title         TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at    TEXT NOT NULL DEFAULT (datetime('now')),
    session_state TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS ix_conversations_user_updated
    ON conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    tier            TEXT,
    sources_json    TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS ix_messages_conv
    ON messages(conversation_id, id);
"""


def _connect() -> sqlite3.Connection:
    """Open a connection with foreign-keys ON and Row factory for dict-ish rows."""
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def cursor() -> Iterator[sqlite3.Cursor]:
    """Context manager that yields a cursor, commits on success, closes always.

    Usage:
        with cursor() as cur:
            cur.execute(...)
            rows = cur.fetchall()
    """
    conn = _connect()
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Idempotent — safe to call on every server start."""
    conn = _connect()
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()

import os
import sqlite3
from typing import List, Dict

# Path to the SQLite DB file (can be overridden via env var)
DB_PATH = os.getenv("CONVERSATION_DB", "conversation_memory.db")

# Global connection (lazy init, thread‑safe for our simple use‑case)
_CONN: sqlite3.Connection | None = None

def _connect() -> sqlite3.Connection:
    """Create or return the singleton SQLite connection."""
    global _CONN
    if _CONN is None:
        # ``check_same_thread=False`` allows FastAPI workers to share the connection.
        _CONN = sqlite3.connect(DB_PATH, check_same_thread=False)
        _CONN.row_factory = sqlite3.Row
    return _CONN

def init_db() -> None:
    """Create the ``conversations`` table if it does not exist."""
    conn = _connect()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            turn INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            chunk_ids TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()

def add_turn(session_id: str, question: str, answer: str, chunk_ids: str = "") -> None:
    """Insert a new turn for the given session.

    ``turn`` is a monotonically increasing integer per session, making ordering easy.
    """
    conn = _connect()
    cur = conn.execute(
        "SELECT MAX(turn) FROM conversations WHERE session_id = ?",
        (session_id,)
    )
    last_turn = cur.fetchone()[0] or 0
    conn.execute(
        """
        INSERT INTO conversations (session_id, turn, question, answer, chunk_ids)
        VALUES (?, ?, ?, ?, ?)
        """,
        (session_id, last_turn + 1, question, answer, chunk_ids),
    )
    conn.commit()

def get_history(session_id: str, limit: int = 5) -> List[Dict]:
    """Return the most recent ``limit`` turns for ``session_id``.

    The rows are returned oldest → newest (so they can be concatenated
    directly into a prompt).
    """
    conn = _connect()
    cur = conn.execute(
        """
        SELECT question, answer, chunk_ids
        FROM conversations
        WHERE session_id = ?
        ORDER BY turn DESC
        LIMIT ?
        """,
        (session_id, limit),
    )
    rows = cur.fetchall()[::-1]  # reverse chronological order
    return [
        {
            "question": r["question"],
            "answer": r["answer"],
            "chunk_ids": r["chunk_ids"]
        }
        for r in rows
    ]

def purge_session(session_id: str) -> None:
    """Delete all stored turns for a session – useful for logout or testing."""
    conn = _connect()
    conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
    conn.commit()

"""
memory.py — SQLite-backed session persistence for conversation history.

This module provides a simple interface to store and retrieve chat history
across application restarts, making the AI interactions feel more personal
and continuous.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)


class SessionMemory:
    """Manages SQLite storage for conversation history."""

    def __init__(self, db_path: str | Path = "session_memory.db") -> None:
        self.db_path = Path(db_path)
        try:
            self._init_db()
        except sqlite3.Error as exc:
            logger.error("Failed to initialize session memory: %s", exc)

    def _init_db(self) -> None:
        """Create the table if it doesn't exist."""
        with sqlite3.connect(self.db_path, check_same_thread=False) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_message(self, role: str, content: str) -> None:
        """Append a new message to the persistent store."""
        try:
            with sqlite3.connect(self.db_path, check_same_thread=False) as conn:
                conn.execute(
                    "INSERT INTO history (role, content) VALUES (?, ?)",
                    (role, content),
                )
                conn.commit()
        except sqlite3.Error as exc:
            logger.error("Failed to save message to memory: %s", exc)

    def load_history(self, limit: int = 20) -> list[tuple[str, str]]:
        """Retrieve the last N messages from the store."""
        try:
            with sqlite3.connect(self.db_path, check_same_thread=False) as conn:
                cursor = conn.execute(
                    "SELECT role, content FROM history ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
                # Revert to chronological order
                rows = cursor.fetchall()
                return [(r[0], r[1]) for r in reversed(rows)]
        except sqlite3.Error as exc:
            logger.error("Failed to load history from memory: %s", exc)
            return []

    def clear(self) -> None:
        """Wipe all history (useful for manual resets)."""
        try:
            with sqlite3.connect(self.db_path, check_same_thread=False) as conn:
                conn.execute("DELETE FROM history")
                conn.commit()
            logger.info("Session memory cleared")
        except sqlite3.Error as exc:
            logger.error("Failed to clear session memory: %s", exc)


"""Answer store of the language-model cache in one SQLite file.

The file store of ``linking.extract`` keeps one fsynced file per answer, which
exhausts the inodes of a disk at tens of millions of references. This store
keeps all answers of one cache directory in the single file
``<cache_dir>/answers.sqlite``.

The key is the cache key of ``linking.extract`` and the value is the text
that the file store writes into the answer file, byte for byte, so a replay
from this store is identical to a replay from the files. This module does not
parse the value.

Every ``put`` is committed on its own, so a crash loses at most the answer
in flight and a rerun resumes. The database runs in WAL mode with a busy
timeout, so several threads and several processes may write at the same
time. That holds on a local disk only; WAL does not work on NFS or Lustre.
Each thread uses its own connection.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

ANSWER_STORE_FILE = "answers.sqlite"
BUSY_TIMEOUT_SECONDS = 120.0


class AnswerStore:
    """Key to answer text map of one cache directory, backed by SQLite."""

    def __init__(self, cache_dir: Path) -> None:
        self._path = cache_dir / ANSWER_STORE_FILE
        self._local = threading.local()
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Opening creates the schema, so that a bad path fails at once.
        self._get_connection()

    def get(self, key: str) -> str | None:
        """Return the stored text of ``key``, or ``None`` if there is none."""
        row = (
            self._get_connection()
            .execute("SELECT value FROM answers WHERE key = ?", (key,))
            .fetchone()
        )
        return None if row is None else str(row[0])

    def put(self, key: str, value: str) -> None:
        """Store ``value`` under ``key`` and commit; an old value is replaced."""
        connection = self._get_connection()
        with connection:
            connection.execute(
                "INSERT OR REPLACE INTO answers (key, value) VALUES (?, ?)",
                (key, value),
            )

    def put_missing(self, items: list[tuple[str, str]]) -> int:
        """Store the items whose key is absent, in one commit; return how many."""
        connection = self._get_connection()
        with connection:
            before = connection.total_changes
            connection.executemany(
                "INSERT OR IGNORE INTO answers (key, value) VALUES (?, ?)", items
            )
            return connection.total_changes - before

    def count(self) -> int:
        """Return the number of stored answers."""
        row = self._get_connection().execute("SELECT COUNT(*) FROM answers")
        return int(row.fetchone()[0])

    def close(self) -> None:
        """Close the connection of the calling thread."""
        connection: sqlite3.Connection | None = getattr(
            self._local, "connection", None
        )
        if connection is not None:
            connection.close()
            self._local.connection = None

    def _get_connection(self) -> sqlite3.Connection:
        """Return the connection of the calling thread, opening it if needed."""
        connection: sqlite3.Connection | None = getattr(
            self._local, "connection", None
        )
        if connection is None:
            connection = sqlite3.connect(self._path, timeout=BUSY_TIMEOUT_SECONDS)
            connection.execute(
                f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT_SECONDS * 1000)}"
            )
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS answers "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID"
            )
            connection.commit()
            self._local.connection = connection
        return connection

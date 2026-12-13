"""A LangGraph store in a SQLite file, so that saved preferences outlive the process.

LangGraph's own SQLite store is in a separate package. This one has only what the agent needs:
put, get and delete.
"""

import asyncio
import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from langgraph.store.base import BaseStore, GetOp, Item, Op, PutOp, Result

ROOT = Path(__file__).resolve().parent.parent
STORE_PATH = ROOT / "cache" / "store.sqlite"

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS items (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
)"""
# On a conflict, created_at is left out, so it keeps the time of the first save.
SAVE_ITEM = """
INSERT INTO items (namespace, key, value, created_at, updated_at) VALUES (?, ?, ?, ?, ?)
ON CONFLICT (namespace, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
"""


def get_item(connection: sqlite3.Connection, op: GetOp) -> Item | None:
    """Return the saved item, or None."""
    row = connection.execute(
        "SELECT value, created_at, updated_at FROM items WHERE namespace = ? AND key = ?",
        (json.dumps(op.namespace), op.key),
    ).fetchone()
    if row is None:
        return None
    value, created_at, updated_at = row
    return Item(
        value=json.loads(value),
        key=op.key,
        namespace=op.namespace,
        created_at=datetime.fromisoformat(created_at),
        updated_at=datetime.fromisoformat(updated_at),
    )


def put_item(connection: sqlite3.Connection, op: PutOp) -> None:
    """Save the item. LangGraph asks for a deletion by putting None."""
    # As JSON, because joining the parts could make two namespaces look the same.
    namespace = json.dumps(op.namespace)
    if op.value is None:
        connection.execute(
            "DELETE FROM items WHERE namespace = ? AND key = ?", (namespace, op.key)
        )
        return
    now = datetime.now(timezone.utc).isoformat()
    connection.execute(SAVE_ITEM, (namespace, op.key, json.dumps(op.value), now, now))


class SQLiteStore(BaseStore):
    """Keeps items in a SQLite file. BaseStore builds put, get and delete on batch."""

    def __init__(self, path: Path) -> None:
        """Set the file, which is created on first use."""
        self.path = path

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Run the operations in one transaction."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A new connection each time, because the nodes run in different threads. "with
        # connection" only ends the transaction, so closing is needed as well.
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(CREATE_TABLE)
            return [self._run(connection, op) for op in ops]

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Run the operations in a thread, because sqlite3 would block the event loop."""
        return await asyncio.to_thread(self.batch, ops)

    def _run(self, connection: sqlite3.Connection, op: Op) -> Result:
        """Run one operation."""
        if isinstance(op, GetOp):
            return get_item(connection, op)
        if isinstance(op, PutOp):
            return put_item(connection, op)
        raise NotImplementedError(f"{type(op).__name__} is not supported by SQLiteStore")


def open_store() -> SQLiteStore:
    """Return the store that the command line and the API share."""
    return SQLiteStore(STORE_PATH)

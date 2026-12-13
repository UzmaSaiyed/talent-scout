import asyncio
import sqlite3

import pytest
from langgraph.store.base import GetOp, PutOp

from src import store as store_module
from src.store import SQLiteStore, get_item, open_store, put_item

NAMESPACE = ("preferences", "ana")


@pytest.fixture
def path(tmp_path):
    """Return a file in a folder that does not exist yet."""
    return tmp_path / "new" / "store.sqlite"


def test_items_are_still_there_for_another_store_on_the_same_file(path):
    SQLiteStore(path).put(NAMESPACE, "currency", {"value": "USD"})
    item = SQLiteStore(path).get(NAMESPACE, "currency")
    assert (item.namespace, item.key, item.value) == (NAMESPACE, "currency", {"value": "USD"})


def test_missing_item_is_none(path):
    assert SQLiteStore(path).get(NAMESPACE, "currency") is None


def test_put_replaces_the_value_and_keeps_the_creation_time(path):
    store = SQLiteStore(path)
    store.put(NAMESPACE, "currency", {"value": "USD"})
    first = store.get(NAMESPACE, "currency")
    store.put(NAMESPACE, "currency", {"value": "EUR"})
    second = store.get(NAMESPACE, "currency")
    assert second.value == {"value": "EUR"}
    assert second.created_at == first.created_at
    assert second.updated_at >= first.updated_at


def test_delete_removes_only_that_item(path):
    store = SQLiteStore(path)
    store.put(NAMESPACE, "currency", {"value": "USD"})
    store.put(NAMESPACE, "country", {"value": "us"})
    store.delete(NAMESPACE, "currency")
    assert store.get(NAMESPACE, "currency") is None
    assert store.get(NAMESPACE, "country").value == {"value": "us"}


def test_namespaces_are_kept_apart(path):
    store = SQLiteStore(path)
    store.put(("a", "b"), "key", {"value": 1})
    for other in (("a",), ("a", "c"), ("a b",), ("b", "a")):
        assert store.get(other, "key") is None


def test_async_put_and_get(path):
    async def put_and_get():
        store = SQLiteStore(path)
        await store.aput(NAMESPACE, "currency", {"value": "USD"})
        return await store.aget(NAMESPACE, "currency")

    assert asyncio.run(put_and_get()).value == {"value": "USD"}


def test_search_is_refused_instead_of_finding_nothing(path):
    with pytest.raises(NotImplementedError, match="SearchOp"):
        SQLiteStore(path).search(("preferences",))


def test_damaged_file_raises_a_sqlite_error(path):
    path.parent.mkdir()
    path.write_text("this is not a database, " * 50)
    with pytest.raises(sqlite3.DatabaseError):
        SQLiteStore(path).get(NAMESPACE, "currency")


def test_open_store_creates_no_file_until_it_is_used(monkeypatch, path):
    monkeypatch.setattr(store_module, "STORE_PATH", path)
    store = open_store()
    assert store.path == path and not path.parent.exists()
    store.get(NAMESPACE, "currency")
    assert path.exists()


def test_put_item_and_get_item_share_a_connection():
    connection = sqlite3.connect(":memory:")
    connection.execute(store_module.CREATE_TABLE)
    put_item(connection, PutOp(NAMESPACE, "currency", {"value": "USD"}))
    assert get_item(connection, GetOp(NAMESPACE, "currency")).value == {"value": "USD"}
    connection.close()

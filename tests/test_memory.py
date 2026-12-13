import re

import pytest
from langgraph.store.memory import InMemoryStore

from src.memory import (
    USER_ID_PATTERN,
    describe_preferences,
    fill_request,
    get_user_id,
    load_preferences,
    preference_namespace,
    save_preferences,
    valid_preferences,
)
from src.state import HiringRequest

ALL = {"currency": "USD", "country": "us", "max_days_old": 60}


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"configurable": {"user_id": "ana"}}, "ana"),
        ({"configurable": {"user_id": None}}, None),
        ({"configurable": {"user_id": ""}}, None),
        ({}, None),
    ],
)
def test_get_user_id(config, expected):
    assert get_user_id(config) == expected


def test_preference_namespace():
    assert preference_namespace("ana") == ("preferences", "ana")


def test_saved_preferences_can_be_loaded_by_their_user_only():
    store = InMemoryStore()
    assert save_preferences(store, "ana", ALL) == ALL
    assert load_preferences(store, "ana") == ALL
    assert load_preferences(store, "ben") == {}


def test_without_a_user_nothing_is_saved_or_loaded():
    store = InMemoryStore()
    assert save_preferences(store, None, ALL) == {}
    assert load_preferences(store, None) == {}
    assert store.search(()) == []


def test_save_returns_only_changes_and_keeps_the_rest():
    store = InMemoryStore()
    save_preferences(store, "ana", ALL)
    changed = save_preferences(store, "ana", {"currency": "usd", "max_days_old": 45})
    assert changed == {"max_days_old": 45}
    assert load_preferences(store, "ana") == ALL | {"max_days_old": 45}


@pytest.mark.parametrize(
    "stated, expected",
    [
        ({"currency": " usd ", "country": "UK", "max_days_old": 1}, ("USD", "gb", 1)),
        ({"currency": "dollars", "country": "India", "max_days_old": 0}, ()),
        # A valid code, but Adzuna has no data for it, so every later search would fail.
        ({"currency": "", "country": "ae", "max_days_old": 91}, ()),
        ({"currency": None, "country": None, "max_days_old": None}, ()),
        ({}, ()),
    ],
)
def test_valid_preferences(stated, expected):
    assert tuple(valid_preferences(stated).values()) == expected


def test_describe_preferences():
    assert describe_preferences(ALL) == ["currency=USD", "country=us", "max_days_old=60"]


def test_fill_request_only_fills_gaps():
    request = HiringRequest(role="Nurse", country="gb")
    filled, used = fill_request(request, ALL)
    assert filled == HiringRequest(role="Nurse", country="gb", currency="USD", max_days_old=60)
    assert used == {"currency": "USD", "max_days_old": 60}
    assert request.currency is None


@pytest.mark.parametrize(
    "user_id, valid",
    [("demo-user", True), ("a" * 64, True), ("a" * 65, False), ("", False), ("a@b.com", False)],
)
def test_user_id_pattern(user_id, valid):
    assert bool(re.fullmatch(USER_ID_PATTERN, user_id)) is valid

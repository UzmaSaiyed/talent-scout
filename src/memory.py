"""Long-term memory: the preferences a user stated in earlier runs."""

import re
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from src.planning import MAX_DAYS_OLD_LIMITS
from src.state import HiringRequest, normalise_country
from src.tools import SUPPORTED_COUNTRIES

# Fields of HiringRequest that are remembered. "country" holds the user's default country.
PREFERENCE_NAMES = ("currency", "country", "max_days_old")
# The ID becomes part of a namespace, in which the store allows no dots and no empty names.
USER_ID_PATTERN = r"[A-Za-z0-9_-]{1,64}"


def get_user_id(config: RunnableConfig) -> str | None:
    """Return the user of this run, or None, in which case nothing is remembered."""
    return config.get("configurable", {}).get("user_id") or None


def preference_namespace(user_id: str) -> tuple[str, str]:
    """Return where the user's preferences are kept in the store."""
    return ("preferences", user_id)


def load_preferences(store: BaseStore, user_id: str | None) -> dict[str, Any]:
    """Return the user's saved preferences by name."""
    if user_id is None:
        return {}
    namespace = preference_namespace(user_id)
    items = {name: store.get(namespace, name) for name in PREFERENCE_NAMES}
    return {name: item.value["value"] for name, item in items.items() if item is not None}


def valid_preferences(stated: dict[str, Any]) -> dict[str, Any]:
    """Return the stated preferences in their standard form, without unusable ones.

    Those are dropped instead of raising an error: a bad value must not end this run, and
    saving it would spoil every later one.
    """
    valid: dict[str, Any] = {}
    currency = (stated.get("currency") or "").strip().upper()
    if re.fullmatch(r"[A-Z]{3}", currency):
        valid["currency"] = currency
    try:
        country = normalise_country(stated.get("country"))
    except ValueError:
        country = None
    if country in SUPPORTED_COUNTRIES:
        valid["country"] = country
    days, (low, high) = stated.get("max_days_old"), MAX_DAYS_OLD_LIMITS
    if days is not None and low <= days <= high:
        valid["max_days_old"] = days
    return valid


def save_preferences(
    store: BaseStore, user_id: str | None, stated: dict[str, Any]
) -> dict[str, Any]:
    """Save the usable preferences, and return those that are new or different."""
    if user_id is None:
        return {}
    saved = load_preferences(store, user_id)
    changed = {
        name: value for name, value in valid_preferences(stated).items() if saved.get(name) != value
    }
    for name, value in changed.items():
        # One entry each, so that two runs at once cannot undo each other's changes.
        store.put(preference_namespace(user_id), name, {"value": value})
    return changed


def describe_preferences(preferences: dict[str, Any]) -> list[str]:
    """Show each preference as text, e.g. "currency=USD"."""
    return [f"{name}={value}" for name, value in preferences.items()]


def fill_request(
    request: HiringRequest, preferences: dict[str, Any]
) -> tuple[HiringRequest, dict[str, Any]]:
    """Fill the gaps in the request, and return it with the preferences that were used."""
    used = {
        name: value for name, value in preferences.items() if getattr(request, name) is None
    }
    return request.model_copy(update=used), used

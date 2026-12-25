"""Look for text in what MongoDB really holds, not in what an API chooses to return."""

from typing import Any

from pymongo.database import Database


def places_holding(text: str, db: Database[dict[str, Any]]) -> set[str]:
    """Every "collection.field" in the database whose raw value contains the text."""
    return {
        f"{name}.{field}"
        for name in db.list_collection_names()
        for document in db[name].find()
        for field, value in document.items()
        if _holds(value, text)
    }


def _holds(value: Any, text: str) -> bool:
    """Checkpoints are msgpack bytes, which keep strings as plain UTF-8."""
    if isinstance(value, bytes):
        return text.encode() in value
    if isinstance(value, dict):
        return any(_holds(inner, text) for inner in value.values())
    if isinstance(value, list):
        return any(_holds(inner, text) for inner in value)
    return isinstance(value, str) and text in value

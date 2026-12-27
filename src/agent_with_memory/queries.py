"""The queries that more than one module needs. Each names its user.

`closed_by` and `newest` are parts of such queries, and `closing` is an update.
"""

from collections.abc import Sequence
from datetime import datetime

from pymongo import DESCENDING
from pymongo.collection import Collection

from agent_with_memory.documents import Document, Fact, to_fact


def current(user: str) -> Document:
    """Matches the user's current facts."""
    return {"kind": "fact", "user": user, "current": True}


def closed_by(facts: Sequence[str]) -> Document:
    """Matches a fact that is not current because one of these facts was the last to replace it."""
    last = {"$in": [{"$last": "$changes.replaced_by"}, {"$literal": facts}]}
    # The first condition alone would also match an earlier change. It is here for its index.
    return {"changes.replaced_by": {"$in": facts}, "current": False, "$expr": last}


def newest(
    collection: Collection[Document], where: Document, field: str, limit: int = 0
) -> list[Document]:
    """The documents that are last by `field`, last first. All of them without a limit."""
    found = collection.find(where, {"embedding": 0})
    return list(found.sort([(field, DESCENDING), ("_id", DESCENDING)]).limit(limit))


def closing(by: str, time: datetime) -> Document:
    """The update that closes a fact, because the fact `by` replaces it."""
    return {"$set": {"current": False}, "$push": {"changes": {"time": time, "replaced_by": by}}}


def facts_by_id(collection: Collection[Document], user: str, ids: Sequence[str]) -> dict[str, Fact]:
    """The user's facts with these ids, current or not. One that is deleted is missing."""
    stored = {"_id": {"$in": ids}, "kind": "fact", "user": user}
    found = collection.find(stored, {"embedding": 0})
    return {document["_id"]: to_fact(document) for document in found}


def own_event(collection: Collection[Document], user: str, event_id: str) -> Document:
    """A message that the user said. Raises if the id is anything else."""
    mine = {"_id": event_id, "kind": "event", "user": user, "role": "user"}
    event = collection.find_one(mine)
    if event is None:
        raise ValueError(f"User {user!r} has no message {event_id!r}.")
    return event

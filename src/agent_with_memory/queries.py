"""The queries that more than one module needs. Each names its user.

Only `closed_by` does not. It is a part of queries that do.
"""

from collections.abc import Sequence

from pymongo import DESCENDING
from pymongo.collection import Collection

from agent_with_memory.documents import Document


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


def own_event(collection: Collection[Document], user: str, event_id: str) -> Document:
    """A message that the user said. Raises if the id is anything else."""
    mine = {"_id": event_id, "kind": "event", "user": user, "role": "user"}
    event = collection.find_one(mine)
    if event is None:
        raise ValueError(f"User {user!r} has no message {event_id!r}.")
    return event

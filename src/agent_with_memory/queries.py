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


def answered(collection: Collection[Document], user: str, messages: Sequence[Document]) -> set[str]:
    """The ids of those of these messages of the user that a stored reply still answers.

    Each needs `_id`, `conversation` and `answered_by`.
    """
    replies = {"kind": "event", "user": user, "role": "assistant"}
    # By id first. `answered_by` names one reply, and it may be gone although another is left.
    names = [m["answered_by"] for m in messages if m.get("answered_by")]
    named = collection.find({**replies, "_id": {"$in": names}}, {"_id": 1})
    there = {reply["_id"] for reply in named}
    found = {m["_id"] for m in messages if m.get("answered_by") in there}
    if lost := [m for m in messages if m.get("answered_by") and m["_id"] not in found]:
        those = {"$in": [m["_id"] for m in lost]}
        where = {"$in": [m["conversation"] for m in lost]}
        others = collection.find(
            {**replies, "conversation": where, "answers": those}, {"answers": 1}
        )
        ids = {m["_id"] for m in lost}
        found |= ids & {id for reply in others for id in reply["answers"]}
    return found


def recallable(collection: Collection[Document], user: str, ids: Sequence[str]) -> list[Document]:
    """Those of these messages of the user that may be recalled, in the order of `ids`.

    One has a `statement`, a reply that is still stored, and no fact that is not current. Asked of
    the collection, because what a search index holds may be out of date.
    """
    mine = {"_id": {"$in": ids}, "kind": "event", "user": user, "role": "user"}
    stored = list(collection.find({**mine, "statement": {"$exists": True}}, {"embedding": 0}))
    with_reply = answered(collection, user, stored)
    outdated = {"kind": "fact", "user": user, "source": {"$in": ids}, "current": False}
    stale = {fact["source"] for fact in collection.find(outdated, {"source": 1})}
    found = {m["_id"]: m for m in stored if m["_id"] in with_reply - stale}
    return [found[id] for id in ids if id in found]

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from bson import ObjectId
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pymongo import ASCENDING, DESCENDING
from pymongo.collection import Collection

NEWEST_FACTS = 10


@dataclass(frozen=True)
class Event:
    """One message as it was said. Its id is the LangChain message id."""

    id: str
    role: Literal["user", "assistant"]
    text: str
    time: datetime
    extraction_failed: bool


@dataclass(frozen=True)
class Change:
    """One change to a fact: a newer fact replaced it, or the user restored it."""

    time: datetime
    replaced_by: str | None  # The newer fact's id. None means the user restored this one.


@dataclass(frozen=True)
class Fact:
    """One statement about one user, and the event it came from. `time` is when it was said."""

    id: str
    text: str
    source: str
    time: datetime
    current: bool
    changes: tuple[Change, ...]


@dataclass(frozen=True)
class NewFact:
    """A fact to store. `replaces` holds the ids of the current facts that it makes untrue."""

    text: str
    replaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Checked here because a language model fills these in, whatever the types say.
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("A fact needs a text.")
        if not isinstance(self.replaces, tuple) or not all(
            isinstance(fact_id, str) for fact_id in self.replaces
        ):
            raise ValueError(f"`replaces` must be a tuple of fact ids, not {self.replaces!r}.")


class Memory:
    """Everything stored about a user, in one collection of events and facts.

    All queries live here, and each one names its user.
    """

    def __init__(self, collection: Collection[dict[str, Any]]) -> None:
        in_utc = collection.codec_options.with_options(tz_aware=True)
        self._collection = collection.with_options(codec_options=in_utc)

    def config(self, user: str, conversation: str) -> RunnableConfig:
        """The config to call the agent with. It names the thread, so never build one by hand."""
        return {"configurable": {"thread_id": _thread_id(user, conversation)}}

    def owner(self, thread_id: str | None) -> tuple[str, str]:
        """The user and conversation behind a thread id. Refuses an id `config` did not make."""
        try:
            user, conversation = json.loads(thread_id or "")
            # Encoded again, because other JSON could name the same pair with a different thread.
            if _thread_id(user, conversation) == thread_id:
                return user, conversation
        except (TypeError, ValueError):
            pass
        raise ValueError(
            f"Thread id {thread_id!r} was not made by Memory. "
            "Call the agent with memory.config(user, conversation)."
        )

    def remember(self, user: str, conversation: str, message: AnyMessage) -> None:
        """Store a message as an event."""
        self._collection.insert_one(
            {
                "_id": message.id,
                "kind": "event",
                "user": user,
                "conversation": conversation,
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "text": message.text,
                "time": datetime.now(UTC),
            }
        )

    def remember_facts(self, user: str, source: str, facts: Sequence[NewFact]) -> None:
        """Store facts found in the event `source`, which must be this user's own.

        `replaces` is only a proposal. Of the facts it names, those that are this user's, current
        and said earlier are replaced. The others stay as they are.
        """
        event = self._collection.find_one({"_id": source, "kind": "event", "user": user})
        if event is None:
            raise ValueError(f"User {user!r} has no message {source!r}.")
        if not facts:
            return
        now = datetime.now(UTC)
        documents = [
            {
                "_id": str(ObjectId()),
                "kind": "fact",
                "user": user,
                "text": fact.text,
                "source": source,
                "time": event["time"],
                "current": True,
                "current_since": now,
                "changes": [],
            }
            for fact in facts
        ]
        # Stored before the old facts are closed, so that a crash in between loses nothing.
        self._collection.insert_many(documents)
        for fact, document in zip(facts, documents, strict=True):
            if fact.replaces:
                self._collection.update_many(
                    {
                        "_id": {"$in": fact.replaces},
                        "kind": "fact",
                        "user": user,
                        "current": True,
                        "time": {"$lt": event["time"]},
                    },
                    {
                        "$set": {"current": False},
                        "$push": {"changes": {"time": now, "replaced_by": document["_id"]}},
                    },
                )

    def restore(self, user: str, fact_id: str) -> None:
        """Make a replaced fact current again. The fact that replaced it stays current too."""
        now = datetime.now(UTC)
        result = self._collection.update_one(
            {"_id": fact_id, "kind": "fact", "user": user, "current": False},
            {
                "$set": {"current": True, "current_since": now},
                "$push": {"changes": {"time": now, "replaced_by": None}},
            },
        )
        if not result.matched_count:
            raise ValueError(f"User {user!r} has no replaced fact {fact_id!r}.")

    def mark_extraction_failed(self, user: str, source: str) -> None:
        """Record on the event that its facts were not saved."""
        self._collection.update_one(
            {"_id": source, "kind": "event", "user": user}, {"$set": {"extraction_failed": True}}
        )

    def recall(self, user: str) -> list[Fact]:
        """The facts to send with a turn: the ones that became current last."""
        return self.current_facts(user, limit=NEWEST_FACTS)

    def current_facts(self, user: str, limit: int = 0) -> list[Fact]:
        """The user's current facts, the last to become current first. All of them without a limit.

        Reads the collection and not a search index, so a new fact is there at once.
        """
        found = self._collection.find({"kind": "fact", "user": user, "current": True})
        newest = found.sort([("current_since", DESCENDING), ("_id", DESCENDING)]).limit(limit)
        return [_fact(document) for document in newest]

    def fact_history(self, user: str, fact_id: str) -> list[Fact]:
        """A fact and every fact behind it: those it replaced, those they replaced, and so on.

        Each is listed once, the last said first. A fact that was restored is still listed, because
        its changes tell what happened.
        """
        users_facts = {"kind": "fact", "user": user}
        found = self._collection.aggregate(
            [
                {"$match": {"_id": fact_id, **users_facts}},
                {
                    "$graphLookup": {
                        "from": self._collection.name,
                        "startWith": "$_id",
                        "connectFromField": "_id",
                        "connectToField": "changes.replaced_by",
                        "restrictSearchWithMatch": users_facts,
                        "as": "older",
                    }
                },
            ]
        )
        history = [_fact(document) for fact in found for document in (fact, *fact["older"])]
        return sorted(history, key=lambda fact: (fact.time, fact.id), reverse=True)

    def events(self, user: str, conversation: str) -> list[Event]:
        """A conversation as it was said, oldest first."""
        found = self._collection.find({"kind": "event", "user": user, "conversation": conversation})
        return [
            Event(
                id=event["_id"],
                role=event["role"],
                text=event["text"],
                time=event["time"],
                extraction_failed=event.get("extraction_failed", False),
            )
            for event in found.sort("time", ASCENDING)
        ]


def _fact(document: dict[str, Any]) -> Fact:
    return Fact(
        id=document["_id"],
        text=document["text"],
        source=document["source"],
        time=document["time"],
        current=document["current"],
        changes=tuple(Change(**change) for change in document["changes"]),
    )


def _thread_id(user: str, conversation: str) -> str:
    """JSON quotes both names, so no two pairs share an id, whatever characters they contain."""
    if not all(isinstance(name, str) and name for name in (user, conversation)):
        raise ValueError("Memory needs a user and a conversation, both non-empty strings.")
    return json.dumps([user, conversation])

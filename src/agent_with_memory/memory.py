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
class Fact:
    """One statement about one user, and the event it came from."""

    id: str
    text: str
    source: str
    time: datetime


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

    def remember_facts(self, user: str, source: str, texts: Sequence[str]) -> None:
        """Store facts found in the event `source`, which must be this user's own."""
        if isinstance(texts, str):
            raise TypeError("Facts must be a list of strings, not one string.")
        event = self._collection.find_one({"_id": source, "kind": "event", "user": user})
        if event is None:
            raise ValueError(f"User {user!r} has no message {source!r}.")
        if texts:
            self._collection.insert_many(
                {
                    "_id": str(ObjectId()),
                    "kind": "fact",
                    "user": user,
                    "text": text,
                    "source": source,
                    "time": event["time"],
                }
                for text in texts
            )

    def mark_extraction_failed(self, user: str, source: str) -> None:
        """Record on the event that its facts were not saved."""
        self._collection.update_one(
            {"_id": source, "kind": "event", "user": user}, {"$set": {"extraction_failed": True}}
        )

    def recall(self, user: str) -> list[Fact]:
        """The user's newest facts, newest first. Reads the collection, so a new fact is there."""
        found = self._collection.find({"kind": "fact", "user": user})
        newest = found.sort([("time", DESCENDING), ("_id", DESCENDING)]).limit(NEWEST_FACTS)
        return [Fact(fact["_id"], fact["text"], fact["source"], fact["time"]) for fact in newest]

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


def _thread_id(user: str, conversation: str) -> str:
    """JSON quotes both names, so no two pairs share an id, whatever characters they contain."""
    if not all(isinstance(name, str) and name for name in (user, conversation)):
        raise ValueError("Memory needs a user and a conversation, both non-empty strings.")
    return json.dumps([user, conversation])

import json
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, assert_never

from bson import ObjectId
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from pymongo import ASCENDING, DESCENDING
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from agent_with_memory.search import Search, Searched

# Recall gives this many of the newest, and as many again that search finds.
FACTS = 10
EVENTS = 5

Mode = Literal["none", "log", "facts"]


@dataclass(frozen=True)
class Seen:
    """A memory that was sent with a message, and why: its place among the newest or the found."""

    id: str
    newest: int | None
    found: int | None


@dataclass(frozen=True)
class Receipt:
    """What recall chose for one message, in the order it was sent. It holds no text.

    `search` tells "nothing matched" from "search was not available".
    """

    mode: Mode
    search: Searched
    memories: tuple[Seen, ...]


@dataclass(frozen=True)
class Event:
    """One message as it was said. Its id is the LangChain message id."""

    id: str
    role: Literal["user", "assistant"]
    text: str
    time: datetime
    extraction_failed: bool  # Also true while its facts are being extracted.
    answered_by: str | None  # The reply's id. None for a message whose turn failed or still runs.
    receipt: Receipt | None  # None for a reply, and for a message that recall has not reached.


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

    Every query starts here, and each one names its user.

    `embeddings` decides how recall finds old memories. By default it searches for the words of the
    message. The name of a Voyage AI model, such as "voyage-4", adds search by meaning, with vectors
    that MongoDB makes. A LangChain embeddings object adds the same, with vectors made here.
    """

    def __init__(
        self, collection: Collection[dict[str, Any]], embeddings: Embeddings | str | None = None
    ) -> None:
        in_utc = collection.codec_options.with_options(tz_aware=True)
        self._collection = collection.with_options(codec_options=in_utc)
        self._search = Search(self._collection, embeddings)

    def create_indexes(self, timeout: float = 120) -> None:
        """Create the indexes that are missing, and wait up to `timeout` seconds for them.

        Call it once when you deploy, not in every process. Memory works without it, but then recall
        gives only the newest memories, and slows down as the collection grows.
        """
        newest_first = [("current_since", DESCENDING), ("_id", DESCENDING)]
        self._collection.create_index(["user", "kind", "current", *newest_first])
        self._collection.create_index("changes.replaced_by")
        self._collection.create_index("source")
        self._collection.create_index(["user", "conversation", "time"])
        self._search.create_indexes(timeout)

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

    def remember(self, user: str, conversation: str, *messages: AnyMessage) -> None:
        """Store what the user said in one turn. A message that is already stored stays as it is."""
        now = datetime.now(UTC)
        for place, message in enumerate(messages):
            # A moment apart, so that a message can correct the one before it.
            time = now + timedelta(milliseconds=place)
            self._store_event(user, conversation, "user", message, time)

    def remember_reply(
        self, user: str, conversation: str, reply: AnyMessage, turn: Sequence[str]
    ) -> None:
        """Store the reply to the user's messages `turn`. This completes the turn."""
        self._store_event(user, conversation, "assistant", reply, datetime.now(UTC))
        self._collection.update_many(
            {"_id": {"$in": turn}, "kind": "event", "user": user},
            {"$set": {"answered_by": reply.id}},
        )

    def note_added(self, user: str, source: str, message_ids: Sequence[str]) -> None:
        """Record which messages in the turn of `source` look like the user's and are not."""
        self._collection.update_one(
            {"_id": source, "kind": "event", "user": user}, {"$set": {"added": message_ids}}
        )

    def added(self, user: str, source: str) -> list[str]:
        """The ids that `note_added` recorded."""
        event = self._collection.find_one({"_id": source, "kind": "event", "user": user})
        return list(event.get("added", [])) if event else []

    def _store_event(
        self, user: str, conversation: str, role: str, message: AnyMessage, time: datetime
    ) -> None:
        said = {
            "_id": message.id,
            "kind": "event",
            "user": user,
            "conversation": conversation,
            "role": role,
            "text": message.text,
        }
        event = {**said, "time": time}
        self._search.add_vectors([event])
        with suppress(DuplicateKeyError):
            # The id comes from the caller, so finding it is not enough: all of `said` must match.
            self._collection.update_one(said, {"$setOnInsert": event}, upsert=True)
            return
        raise ValueError(
            f"The message id {message.id!r} is already taken by something else. "
            "Send the message with a new id, or without one."
        )

    def set_facts(self, user: str, source: str, facts: Sequence[NewFact]) -> None:
        """Store the facts found in the user's message `source`, and no others from that message.

        A fact that an earlier attempt found too stays as it is. Its other facts are deleted, and
        what they replaced is current again. But once a later message or the user has changed one of
        the message's facts, nothing here changes: that was decided with more knowledge.

        `replaces` is only a proposal. Of the facts it names, those that are this user's, current,
        said earlier and not restored since are replaced. The others stay as they are.
        """
        event = self._own_event(user, source)
        earlier = self._facts_from(user, source)
        if any(fact["changes"] for fact in earlier):
            self._mark_extraction(user, source, failed=False)
            return
        stored = {fact["_id"] for fact in earlier}
        known = {fact["text"]: fact["_id"] for fact in earlier}
        now = datetime.now(UTC)
        documents = [
            {
                "_id": known.pop(fact.text, None) or str(ObjectId()),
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
        if new := [document for document in documents if document["_id"] not in stored]:
            self._search.add_vectors(new)
            self._collection.insert_many(new)
        replaces = {d["_id"]: f.replaces for d, f in zip(documents, facts, strict=True)}
        for fact_id in stored:
            self._reopen(user, fact_id, apart_from=replaces.get(fact_id, ()))
        if gone := stored - replaces.keys():
            self._collection.delete_many({"_id": {"$in": [*gone]}, "kind": "fact", "user": user})
        for fact_id, replaced in replaces.items():
            if replaced:
                self._collection.update_many(
                    {
                        "_id": {"$in": replaced},
                        "kind": "fact",
                        "user": user,
                        "current": True,
                        "time": {"$lt": event["time"]},
                        # The last change of a current fact is that the user restored it.
                        "changes.time": {"$not": {"$gte": event["time"]}},
                    },
                    {
                        "$set": {"current": False},
                        "$push": {"changes": {"time": now, "replaced_by": fact_id}},
                    },
                )
        self._mark_extraction(user, source, failed=False)

    def _facts_from(self, user: str, source: str) -> list[dict[str, Any]]:
        """The facts that came from one message, current or not."""
        return list(self._collection.find({"kind": "fact", "user": user, "source": source}))

    def _reopen(self, user: str, fact_id: str, apart_from: Sequence[str]) -> None:
        """Make current again what a fact replaced, apart from these."""
        self._collection.update_many(
            {"_id": {"$nin": apart_from}, "kind": "fact", "user": user, **_closed_by([fact_id])},
            {"$set": {"current": True}, "$pop": {"changes": 1}},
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

    def start_extraction(self, user: str, source: str) -> tuple[str, str | None, list[Fact]]:
        """What an extractor needs for the user's message `source`.

        Gives its text, the reply before it, and the facts that are current apart from what the
        message itself has changed. The message counts as failed until `set_facts` is done, so that
        a crash in between shows too.
        """
        event = self._own_event(user, source)
        self._mark_extraction(user, source, failed=True)
        replies = {
            "kind": "event",
            "user": user,
            "conversation": event["conversation"],
            "role": "assistant",
            "time": {"$lt": event["time"]},
        }
        previous = self._newest(replies, "time", 1)
        own = [fact["_id"] for fact in self._facts_from(user, source)]
        others = {"kind": "fact", "user": user, "_id": {"$nin": own}}
        facts = self._newest(
            {**others, "$or": [{"current": True}, _closed_by(own)]}, "current_since"
        )
        return event["text"], previous[0]["text"] if previous else None, [_fact(f) for f in facts]

    def _mark_extraction(self, user: str, source: str, *, failed: bool) -> None:
        self._collection.update_one(
            {"_id": source, "kind": "event", "user": user},
            {"$set": {"extraction_failed": failed}},
        )

    def recall(self, user: str, turn: Sequence[str], mode: Mode = "facts") -> list[Fact | Event]:
        """Choose the memories for the user's messages `turn`, and store the receipt on the last.

        "facts" gives the user's current facts, "log" gives messages from their other conversations,
        and "none" gives nothing. The newest come first, then what search finds for the messages.
        The newest are read from the collection, because the search indexes lag behind it.
        """
        events = [self._own_event(user, id) for id in turn]
        text = "\n".join(event["text"] for event in events)
        newest: list[dict[str, Any]] = []
        found: list[dict[str, Any]] = []
        searched: Searched = "unused"
        match mode:
            case "facts":
                facts = _current_facts(user)
                newest = self._newest(facts, "current_since", FACTS)
                found, searched = self._search.find(text, facts, FACTS)
            case "log":
                elsewhere = {"$ne": events[-1]["conversation"]}
                others = {"kind": "event", "user": user, "conversation": elsewhere}
                with_text = {"text": {"$regex": r"\S"}}  # A picture alone has none.
                newest = self._newest(others | with_text, "time", EVENTS)
                found, searched = self._search.find(text, others, EVENTS)
            case "none":
                pass
            case _:
                assert_never(mode)

        newest_places = {document["_id"]: place for place, document in enumerate(newest, 1)}
        found_places = {document["_id"]: place for place, document in enumerate(found, 1)}
        chosen = {document["_id"]: document for document in [*newest, *found]}
        seen = [
            {"id": id, "newest": newest_places.get(id), "found": found_places.get(id)}
            for id in chosen
        ]
        self._collection.update_one(
            {"_id": turn[-1], "kind": "event", "user": user},
            {"$set": {"receipt": {"mode": mode, "search": searched, "memories": seen}}},
        )
        return [_memory(document) for document in chosen.values()]

    def recalled(self, user: str, source: str) -> list[Fact | Event]:
        """The memories that recall chose for the message `source`, read back by its receipt.

        A fact that was replaced since is still among them. One that no longer exists is not.
        """
        ids = [seen["id"] for seen in self._own_event(user, source)["receipt"]["memories"]]
        found = self._collection.find({"_id": {"$in": ids}, "user": user}, {"embedding": 0})
        documents = {document["_id"]: document for document in found}
        return [_memory(documents[id]) for id in ids if id in documents]

    def current_facts(self, user: str) -> list[Fact]:
        """All the user's current facts, the last to become current first."""
        return [_fact(fact) for fact in self._newest(_current_facts(user), "current_since")]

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
                {"$project": {"embedding": 0, "older.embedding": 0}},
            ]
        )
        history = [_fact(document) for fact in found for document in (fact, *fact["older"])]
        return sorted(history, key=lambda fact: (fact.time, fact.id), reverse=True)

    def events(self, user: str, conversation: str) -> list[Event]:
        """A conversation as it was said, oldest first."""
        found = self._collection.find(
            {"kind": "event", "user": user, "conversation": conversation}, {"embedding": 0}
        )
        return [_event(document) for document in found.sort("time", ASCENDING)]

    def completed_turns(
        self, user: str, conversation: str, apart_from: Sequence[str] = ()
    ) -> list[Event]:
        """The user's messages that have a reply, each turn followed by it, in order of the replies.

        A turn with a message from `apart_from` goes without that message, or altogether if it had
        no other.
        """
        events = self.events(user, conversation)
        asked: dict[str, list[Event]] = {}
        for event in events:
            if event.answered_by and event.id not in apart_from:
                asked.setdefault(event.answered_by, []).append(event)
        return [
            event for reply in events if reply.id in asked for event in (*asked[reply.id], reply)
        ]

    def _own_event(self, user: str, event_id: str) -> dict[str, Any]:
        mine = {"_id": event_id, "kind": "event", "user": user, "role": "user"}
        event: dict[str, Any] | None = self._collection.find_one(mine)
        if event is None:
            raise ValueError(f"User {user!r} has no message {event_id!r}.")
        return event

    def _newest(self, where: dict[str, Any], field: str, limit: int = 0) -> list[dict[str, Any]]:
        """The documents that are last by `field`, last first. All of them without a limit."""
        found = self._collection.find(where, {"embedding": 0})
        return list(found.sort([(field, DESCENDING), ("_id", DESCENDING)]).limit(limit))


def _current_facts(user: str) -> dict[str, Any]:
    return {"kind": "fact", "user": user, "current": True}


def _closed_by(facts: list[str]) -> dict[str, Any]:
    """Matches a fact that is not current because one of these facts was the last to replace it."""
    last = {"$in": [{"$last": "$changes.replaced_by"}, {"$literal": facts}]}
    # The first condition alone would also match an earlier change. It is here for its index.
    return {"changes.replaced_by": {"$in": facts}, "current": False, "$expr": last}


def _memory(document: dict[str, Any]) -> Fact | Event:
    return _fact(document) if document["kind"] == "fact" else _event(document)


def _event(document: dict[str, Any]) -> Event:
    receipt = document.get("receipt")
    if receipt:
        memories = tuple(Seen(**seen) for seen in receipt["memories"])
        receipt = Receipt(receipt["mode"], receipt["search"], memories)
    return Event(
        id=document["_id"],
        role=document["role"],
        text=document["text"],
        time=document["time"],
        extraction_failed=document.get("extraction_failed", False),
        answered_by=document.get("answered_by"),
        receipt=receipt,
    )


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

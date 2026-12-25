from collections.abc import Collection as Ids
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, assert_never

from bson import ObjectId
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import ASCENDING, DESCENDING, ReadPreference
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from agent_with_memory.documents import (
    Event,
    Fact,
    Mode,
    NewFact,
    closed_by,
    to_event,
    to_fact,
    to_memory,
)
from agent_with_memory.forgetting import Forgetting, Forgotten, Preview
from agent_with_memory.saver import RUN, Run, ThreadKeys, make_thread_id, patience
from agent_with_memory.search import Search, Searched

# Recall gives this many of the newest, and as many again that search finds.
FACTS = 10
EVENTS = 5

# What makes two messages with the same id the same message.
SAID = ("_id", "kind", "user", "conversation", "role", "text")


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
        # Only the primary, because another member may still have what was just forgotten.
        self._collection = collection.with_options(in_utc, ReadPreference.PRIMARY)
        self._search = Search(self._collection, embeddings)
        self._keys = ThreadKeys(self._collection)
        self._forgetting = Forgetting(self._collection, self._keys)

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
        return {"configurable": {"thread_id": make_thread_id(user, conversation)}}

    def saver(self, ttl: int | None = None) -> MongoDBSaver:
        """The checkpointer for the agent. `forget` can only reach threads that this one stored.

        It uses the collections "checkpoints" and "checkpoint_writes" beside Memory's own, so have
        one Memory collection in a database. With `ttl`, checkpoints expire after so many seconds.
        """
        return self._keys.saver(ttl)

    def current_run(self, config: RunnableConfig) -> Run:
        """What this run of the graph began with. `saver` has put it in the run's config."""
        run = config["configurable"].get(RUN)
        if isinstance(run, Run) and run.memory == self._collection.full_name:
            return run
        raise ValueError(
            "This agent does not use the saver of its Memory, so nothing could be forgotten. "
            "Create the agent with checkpointer=memory.saver(), also if another graph calls it. If "
            "that one has another Memory, call the agent with memory.config(user, conversation) "
            "alone, because LangGraph takes the saver from the config of the caller."
        )

    def thread_key(self, user: str) -> str:
        """What the writes below take as `key`: read it when a turn begins, and pass it to each.

        They then store nothing if something was forgotten in between, and raise a `ForgottenError`.
        `remember` and `set_facts` also work without it, but then each only notices a forget that
        happens while it runs itself.
        """
        return self._keys.begin(user)

    def remember(
        self, user: str, conversation: str, *messages: AnyMessage, key: str | None = None
    ) -> None:
        """Store what the user said in one turn. A message that is already stored stays as it is."""
        key = key or self.thread_key(user)
        now = datetime.now(UTC)
        # A moment apart, so that a message can correct the one before it.
        events = [
            _new_event(user, conversation, "user", message, now + timedelta(milliseconds=place))
            for place, message in enumerate(messages)
        ]
        self._search.add_vectors(events)
        self._keys.write(user, key, lambda: self._store_events(events))

    def remember_reply(
        self,
        user: str,
        conversation: str,
        reply: AnyMessage,
        turn: Sequence[str],
        key: str,
    ) -> None:
        """Store the reply to the user's messages `turn`. This completes the turn."""
        event = _new_event(user, conversation, "assistant", reply, datetime.now(UTC))
        # Two turns at once may answer the same message, and `answered_by` keeps only the last.
        event["answers"] = [*turn]
        self._search.add_vectors([event])

        def store() -> None:
            self._store_events([event])
            self._collection.update_many(
                {"_id": {"$in": turn}, "kind": "event", "user": user},
                {"$set": {"answered_by": reply.id}},
            )

        self._keys.write(user, key, store)

    @patience()
    def note_added(self, user: str, source: str, message_ids: Sequence[str]) -> None:
        """Record which messages in the turn of `source` look like the user's and are not."""
        self._collection.update_one(
            {"_id": source, "kind": "event", "user": user}, {"$set": {"added": message_ids}}
        )

    def added(self, user: str, source: str) -> list[str]:
        """The ids that `note_added` recorded."""
        event = self._collection.find_one({"_id": source, "kind": "event", "user": user})
        return list(event.get("added", [])) if event else []

    def _store_events(self, events: Sequence[dict[str, Any]]) -> None:
        for event in events:
            # The id comes from the caller, so finding it is not enough: all of this must match.
            said = {field: event[field] for field in SAID}
            with suppress(DuplicateKeyError):
                self._collection.update_one(said, {"$setOnInsert": event}, upsert=True)
                continue
            raise ValueError(
                f"The message id {event['_id']!r} is already taken by something else. "
                "Send the message with a new id, or without one."
            )

    def set_facts(
        self, user: str, source: str, facts: Sequence[NewFact], key: str | None = None
    ) -> None:
        """Store the facts found in the user's message `source`, and no others from that message.

        A fact that an earlier attempt found too stays as it is. Its other facts are deleted, and
        what they replaced is current again. But once a later message or the user has changed one of
        the message's facts, nothing here changes: that was decided with more knowledge.

        `replaces` is only a proposal. Of the facts it names, those that are this user's, current,
        said earlier and not restored since are replaced. The others stay as they are.
        """
        key = key or self.thread_key(user)
        embedded: list[dict[str, Any]] = [{"text": fact.text} for fact in facts]
        self._search.add_vectors(embedded)
        self._keys.write(user, key, lambda: self._set_facts(user, source, facts, embedded))

    def _set_facts(
        self,
        user: str,
        source: str,
        facts: Sequence[NewFact],
        embedded: Sequence[dict[str, Any]],
    ) -> None:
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
                **text_and_vector,
                "_id": known.pop(fact.text, None) or str(ObjectId()),
                "kind": "fact",
                "user": user,
                "source": source,
                "time": event["time"],
                "current": True,
                "current_since": now,
                "changes": [],
            }
            for fact, text_and_vector in zip(facts, embedded, strict=True)
        ]
        if new := [document for document in documents if document["_id"] not in stored]:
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
            {"_id": {"$nin": apart_from}, "kind": "fact", "user": user, **closed_by([fact_id])},
            {"$set": {"current": True}, "$pop": {"changes": 1}},
        )

    @patience()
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
            {**others, "$or": [{"current": True}, closed_by(own)]}, "current_since"
        )
        return event["text"], previous[0]["text"] if previous else None, [to_fact(f) for f in facts]

    @patience()
    def _mark_extraction(self, user: str, source: str, *, failed: bool) -> None:
        self._collection.update_one(
            {"_id": source, "kind": "event", "user": user},
            {"$set": {"extraction_failed": failed}},
        )

    def recall(self, user: str, turn: Sequence[str], mode: Mode, key: str) -> list[Fact | Event]:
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
        receipt = {"mode": mode, "search": searched, "memories": seen}

        def store() -> None:
            self._collection.update_one(
                {"_id": turn[-1], "kind": "event", "user": user}, {"$set": {"receipt": receipt}}
            )

        # Raises if one of the memories was forgotten meanwhile, before any model is sent it.
        self._keys.write(user, key, store)
        return [to_memory(document) for document in chosen.values()]

    def recalled(self, user: str, source: str) -> list[Fact | Event]:
        """The memories that recall chose for the message `source`, read back by its receipt.

        A fact that was replaced since is still among them. One that was deleted is not.
        """
        ids = [seen["id"] for seen in self._own_event(user, source)["receipt"]["memories"]]
        stored = {"_id": {"$in": ids}, "user": user, "kind": {"$ne": "forgotten"}}
        found = self._collection.find(stored, {"embedding": 0})
        documents = {document["_id"]: document for document in found}
        return [to_memory(documents[id]) for id in ids if id in documents]

    def current_facts(self, user: str) -> list[Fact]:
        """All the user's current facts, the last to become current first."""
        return [to_fact(fact) for fact in self._newest(_current_facts(user), "current_since")]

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
        history = [to_fact(document) for fact in found for document in (fact, *fact["older"])]
        return sorted(history, key=lambda fact: (fact.time, fact.id), reverse=True)

    def events(self, user: str, conversation: str) -> list[Event]:
        """A conversation as it was said, oldest first."""
        found = self._collection.find(
            {"kind": "event", "user": user, "conversation": conversation}, {"embedding": 0}
        )
        return [to_event(document) for document in found.sort("time", ASCENDING)]

    def completed_turns(
        self, user: str, conversation: str, apart_from: Sequence[str] = ()
    ) -> list[Event]:
        """The user's messages that have a reply, each turn followed by it, in order of the replies.

        A turn with a message from `apart_from` goes without that message, or altogether if it had
        no other. A message whose reply was forgotten is left out too, because it may say again what
        was forgotten, and because questions without answers confuse a model.
        """
        events = self.events(user, conversation)
        asked: dict[str, list[Event]] = {}
        for event in events:
            if event.answered_by and event.id not in apart_from:
                asked.setdefault(event.answered_by, []).append(event)
        return [
            event for reply in events if reply.id in asked for event in (*asked[reply.id], reply)
        ]

    def preview(self, user: str, fact_id: str) -> Preview:
        """What `forget` would delete with this fact, and what would change. It changes nothing."""
        return self._forgetting.preview(user, fact_id)

    def forget(self, user: str, preview: Preview, keep: Ids[str] | Literal["all"]) -> Forgotten:
        """Delete a fact with everything that `preview` shows: all at once, or nothing.

        `keep` names the replies that stay, by id, or is "all". Every other reply that may repeat
        what is deleted goes, also one that came after the preview.

        Every LangGraph thread of the user goes too. Their conversations go on from the messages
        that remain, without tool calls. A turn that waits for approval ends, and a turn that runs
        now raises a `ForgottenError` and is not stored.

        Raises a `PreviewChangedError` with a new preview, and deletes nothing, if more facts or
        messages would go than were shown.
        """
        return self._forgetting.forget(user, preview, keep)

    def forget_user(self, user: str) -> None:
        """Delete everything stored about a user, their LangGraph threads included.

        It goes in parts. If it raises or is killed, call it again, or the user's next turn deletes
        the rest before it stores anything.
        """
        self._forgetting.forget_user(user)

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


def _new_event(
    user: str, conversation: str, role: str, message: AnyMessage, time: datetime
) -> dict[str, Any]:
    return {
        "_id": message.id,
        "kind": "event",
        "user": user,
        "conversation": conversation,
        "role": role,
        "text": message.text,
        "time": time,
    }

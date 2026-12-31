"""`Memory`: what an application calls to show a user's facts, and to change and delete them."""

from collections.abc import Collection as Ids
from collections.abc import Iterator
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any, Literal

from bson import ObjectId
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import ASCENDING, DESCENDING, ReadPreference, WriteConcern
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.collection import Collection
from pymongo.read_concern import ReadConcern

from agent_with_memory.documents import (
    Document,
    Event,
    Fact,
    NewFact,
    Recalled,
    to_event,
    to_fact,
)
from agent_with_memory.forgetting import Forgetting, Forgotten, Preview
from agent_with_memory.queries import (
    closing,
    current,
    facts_by_id,
    newest,
    own_event,
    recallable,
)
from agent_with_memory.saver import ForgettingSaver
from agent_with_memory.search import CANDIDATES, Query, Search
from agent_with_memory.thread_ids import make_thread_id, named
from agent_with_memory.thread_keys import RUN, Run, ThreadKeys
from agent_with_memory.time_limits import patience
from agent_with_memory.turn import Turn

# The indexes of the collection, but for those of search. `check` looks for them.
INDEX_KEYS = (
    [("user", 1), ("kind", 1), ("current", 1), ("current_since", -1), ("_id", -1)],
    [("changes.replaced_by", 1)],
    [("source", 1)],
    [(field, 1) for field in ("user", "conversation", "role", "time", "began")],
)


class Memory:
    """Everything stored about a user, in one collection of events and facts.

    What happens during a turn is not here: `UserMemoryMiddleware` does that, through a `Turn`.

    `embeddings` decides how recall finds facts that were said long ago. By default it searches for
    the words of the message. The name of a Voyage AI model, such as "voyage-4", adds search by
    meaning, with vectors that MongoDB makes. A LangChain embeddings object adds the same, with
    vectors made here.

    With `recall_messages`, a turn is also sent messages that the user wrote before, in any
    conversation: up to five that search finds, of those that have their reply and whose facts are
    all current. A forget then has more to reach, see `preview`.
    """

    def __init__(
        self,
        collection: Collection[dict[str, Any]],
        embeddings: Embeddings | str | None = None,
        *,
        recall_messages: bool = False,
    ) -> None:
        if isinstance(collection, AsyncCollection):
            # Also in an async app: there the calls run in a thread.
            raise TypeError("Use a collection of a MongoClient, not of an AsyncMongoClient.")
        in_utc = collection.codec_options.with_options(tz_aware=True)
        # Only the primary, because another member may still have what was just forgotten. And no
        # concern of the client's. In our transactions PyMongo would send its write concern with
        # each write, which MongoDB refuses, and most read concerns are refused with a search or in
        # a transaction. The server's own are used, and a transaction asks for a majority.
        self._collection = collection.with_options(
            in_utc, ReadPreference.PRIMARY, WriteConcern(), ReadConcern()
        )
        self._search = Search(self._collection, embeddings)
        self._recall_messages = recall_messages
        self._keys = ThreadKeys(self._collection)
        similar = self._search if recall_messages else None
        self._forgetting = Forgetting(self._collection, self._keys, similar)

    def create_indexes(self, timeout: float = 120) -> None:
        """Create the indexes that are missing, and wait up to `timeout` seconds for them.

        Call it once when you deploy, not in every process. Memory works without it, but then recall
        gives only the newest facts, and slows down as the collection grows.
        """
        for keys in INDEX_KEYS:
            self._collection.create_index(keys)
        self._search.create_indexes(timeout)

    def config(self, user: str, conversation: str) -> RunnableConfig:
        """The config to call the agent with. It names the thread, so never build one by hand."""
        return {"configurable": {"thread_id": make_thread_id(user, conversation)}}

    def saver(self, ttl: int | None = None) -> MongoDBSaver:
        """The checkpointer for the agent. `forget` can only reach threads that this one stored.

        It uses the collections "checkpoints" and "checkpoint_writes" beside Memory's own, so have
        one Memory collection in a database. With `ttl`, checkpoints expire after so many seconds.
        """
        database = self._collection.database
        return ForgettingSaver(self._keys, database.client, database.name, ttl)

    def correct(self, user: str, fact_id: str, text: str) -> Fact:
        """Replace a current fact with the user's own words, and give the new fact.

        No model is asked: `text` is the fact. It is stored as an event too, one that belongs to no
        conversation, so that the fact has a source which `preview` and `forget` can delete.
        """
        NewFact(text)  # Refuses a text that no fact may have.
        refusal = f"User {user!r} has no current fact {fact_id!r}."
        replaceable = {**current(named(user)), "_id": fact_id}
        # Before anything is stored, also the vector and the user's own document.
        with patience():
            if not self._collection.find_one(replaceable, {"_id": 1}):
                raise ValueError(refusal)
        fact: Document = {"statement": text}
        # Before the transaction, because it can take long.
        self._search.add_vectors([fact])
        with patience():
            key = self._keys.key_of(user)
        if key is None:  # Forgotten meanwhile, so there is no fact, and nobody to create.
            raise ValueError(refusal)
        now = datetime.now(UTC)
        # To the millisecond, as MongoDB keeps it, so that what is returned is what is stored.
        now = now.replace(microsecond=now.microsecond // 1000 * 1000)
        event: Document = {"_id": str(ObjectId()), "kind": "event", "user": user}
        event |= {"conversation": None, "role": "user", "text": text, "time": now}
        fact |= {"_id": str(ObjectId()), "kind": "fact", "user": user, "source": event["_id"]}
        fact |= {"time": now, "current": True, "current_since": now, "changes": []}

        def store() -> None:
            replaced = self._collection.update_one(replaceable, closing(fact["_id"], now))
            if not replaced.matched_count:
                raise ValueError(refusal)
            self._collection.insert_one(event)
            self._collection.insert_one(fact)

        self._keys.write(user, key, store)
        return to_fact(fact)

    @patience()
    def restore(self, user: str, fact_id: str) -> None:
        """Make a replaced fact current again. The fact that replaced it stays current too."""
        now = datetime.now(UTC)
        result = self._collection.update_one(
            {"_id": fact_id, "kind": "fact", "user": named(user), "current": False},
            {
                "$set": {"current": True, "current_since": now},
                "$push": {"changes": {"time": now, "replaced_by": None}},
            },
        )
        if not result.matched_count:
            raise ValueError(f"User {user!r} has no replaced fact {fact_id!r}.")

    def current_facts(self, user: str) -> list[Fact]:
        """All the user's current facts, the last stored or restored first."""
        found = newest(self._collection, current(named(user)), "current_since")
        return [to_fact(fact) for fact in found]

    def fact_history(self, user: str, fact_id: str) -> list[Fact]:
        """A fact and every fact behind it: those it replaced, those they replaced, and so on.

        Each is listed once, the last said first. A fact that was restored is still listed, because
        its changes tell what happened.
        """
        users_facts = {"kind": "fact", "user": named(user)}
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

    def events(self, user: str, conversation: str | None) -> list[Event]:
        """A conversation as it was said, oldest first. With None, the user's corrections."""
        said = {"kind": "event", "user": named(user), "conversation": conversation}
        return [to_event(event) for event in self._collection.find(said).sort("time", ASCENDING)]

    def conversations(self, user: str) -> list[str]:
        """The names of the user's conversations, the one with the latest message first."""
        said = {"user": named(user), "conversation": {"$ne": None}}
        last = {"_id": "$conversation", "time": {"$max": "$time"}}
        found = self._collection.aggregate(
            [{"$match": said}, {"$group": last}, {"$sort": {"time": DESCENDING, "_id": ASCENDING}}]
        )
        return [conversation["_id"] for conversation in found]

    def failed_extractions(self, user: str) -> list[Event]:
        """The user's messages that say `extraction_failed`, oldest first.

        Also those of a turn that still runs or waits. See `UserMemoryMiddleware.extract`.
        """
        failed = {"kind": "event", "user": named(user), "extraction_failed": True}
        return [to_event(event) for event in self._collection.find(failed).sort("time", ASCENDING)]

    def recalled(self, user: str, message_id: str) -> list[Recalled]:
        """The facts that were in the request of this message, in their order.

        A fact that was replaced since is among them, with its text and time as sent. Of several
        messages in one call, only the last holds them. It is also empty if recall never reached it.
        """
        message = to_event(own_event(self._collection, named(user), message_id))
        sent = message.receipt.facts if message.receipt else ()
        facts = facts_by_id(self._collection, user, [seen.id for seen in sent])
        sources = [fact.source for fact in facts.values()]
        said = {"kind": "event", "user": user, "_id": {"$in": sources}}
        events = {event["_id"]: to_event(event) for event in self._collection.find(said)}
        return [
            Recalled(seen, fact, events.get(fact.source) if fact else None)
            for seen, fact in ((seen, facts.get(seen.id)) for seen in sent)
        ]

    def recalled_messages(self, user: str, message_id: str) -> list[Event]:
        """The past messages that were in the request of this message, in their order.

        One that was deleted since is not among them. The receipt still has its id.
        """
        message = to_event(own_event(self._collection, named(user), message_id))
        ids = message.receipt.messages if message.receipt else ()
        said = {"kind": "event", "user": user, "_id": {"$in": [*ids]}}
        events = {event["_id"]: to_event(event) for event in self._collection.find(said)}
        return [events[id] for id in ids if id in events]

    def search_messages(self, user: str, query: str) -> list[Event]:
        """Up to ten past messages of the user that fit the query, the best first.

        Of those that a turn could be sent, with `recall_messages`. It is for the screens of an
        application. Do not give it to an agent as a tool: it leaves no receipt, so a forget would
        not know what the agent was told.
        """
        named(user)
        if not self._recall_messages:
            raise ValueError("Messages are searched only with Memory(..., recall_messages=True).")
        said = {"kind": "event", "user": user}
        wanted = Query(said, CANDIDATES, CANDIDATES)
        [(candidates, searched)] = self._search.find_each(query, wanted)
        if searched == "unavailable":
            raise RuntimeError("Search is unavailable. The log says why.")
        with patience():
            ids = [candidate["_id"] for candidate in candidates]
            found = recallable(self._collection, user, ids)
        return [to_event(message) for message in found[:10]]

    def preview(self, user: str, fact_or_message_id: str) -> Preview:
        """What `forget` would delete, and what would change. It changes nothing.

        With `recall_messages` it also lists `similar`: other messages that may say the same.

        With a fact, what it replaced and the messages behind them go. With a message of the user,
        the message and its facts go. What those replaced is current again, unless a fact that stays
        has overtaken them. The id of a correction does what the id of its fact does.
        """
        return self._forgetting.preview(named(user), fact_or_message_id)

    def forget(self, user: str, preview: Preview, keep: Ids[str] | Literal["all"]) -> Forgotten:
        """Delete everything that `preview` shows: all at once, or nothing.

        `keep` names the replies that stay, by id, or is "all". Every other reply that may repeat
        what is deleted goes, also one that came after the preview.

        Every LangGraph thread of the user goes too. Their conversations go on from the messages
        that remain, without tool calls. A turn that waits for approval ends, and a turn that runs
        now raises a `ForgottenError` and is not stored.

        Raises a `PreviewChangedError` with a new preview, and deletes nothing, if more facts or
        messages would go than were shown.
        """
        return self._forgetting.forget(named(user), preview, keep)

    def forget_user(self, user: str) -> None:
        """Delete everything stored about a user, their LangGraph threads included.

        It goes in parts. If it raises or is killed, call it again, or the user's next turn deletes
        the rest before it stores anything.
        """
        self._forgetting.forget_user(named(user))

    def _turn(self, config: RunnableConfig) -> Turn:
        """For `UserMemoryMiddleware`: what the turn that runs with this config reads and stores.

        `saver` has put the run in the config, with the thread key that it began with.
        """
        run = config["configurable"].get(RUN)
        if isinstance(run, Run) and run.memory == self._collection.full_name:
            # The saver refuses this too, but often only when the model or a tool has run.
            run.refuse_branch()
            return self._new_turn(run)
        raise ValueError(
            "This agent does not use the saver of its Memory, so nothing could be forgotten. "
            "Create the agent with checkpointer=memory.saver(), also if another graph calls it. If "
            "that one has another Memory, call the agent with memory.config(user, conversation) "
            "alone, because LangGraph takes the saver from the config of the caller."
        )

    def _turn_of(self, user: str, message_id: str) -> Turn:
        """For `UserMemoryMiddleware.extract`: the same outside a run, for a stored message."""
        # First: it finishes a killed forget, and the message may go with that.
        self._keys.key_of(named(user))
        conversation = own_event(self._collection, user, message_id)["conversation"]
        if conversation is None:
            raise ValueError(f"{message_id!r} is a correction, and no extractor reads one.")
        # Never creates the user: `forget_user` may have run since the line above.
        run = self._keys.join_run(make_thread_id(user, conversation))
        if run is None:
            raise ValueError(f"User {user!r} has no message {message_id!r}.")
        return self._new_turn(run)

    def _retries(
        self, user: str, tries_below: int | None = None, before: datetime | None = None
    ) -> Iterator[tuple[Turn, str]]:
        """For `UserMemoryMiddleware`: the user's failed messages that may be retried, oldest first.

        Each with a turn of its own conversation that begins now, and only then is it asked whether
        the message may be taken. With `tries_below`, those that had fewer automatic retries. With
        `before`, those of turns that began before then.
        """
        failed = {"kind": "event", "user": named(user), "extraction_failed": True}
        # Messages that were stored before there were retries have no count, and none takes them.
        counted = {"$exists": True} if tries_below is None else {"$lt": tries_below}
        older = {} if before is None else {"began": {"$lt": before}}
        found = self._collection.find({**failed, **older, "extraction_tries": counted}, {"_id": 1})
        for message in list(found.sort("time", ASCENDING)):
            # It may be gone since the query.
            with suppress(ValueError):
                turn = self._turn_of(user, message["_id"])
                if turn.may_retry(message["_id"]):
                    yield turn, message["_id"]

    def _new_turn(self, run: Run) -> Turn:
        return Turn(self._collection, self._search, self._keys, run, self._recall_messages)

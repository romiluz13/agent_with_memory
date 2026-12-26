"""`Memory`: all that an application calls to show a user's facts, and to change and delete them."""

from collections.abc import Collection as Ids
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import ASCENDING, DESCENDING, ReadPreference
from pymongo.collection import Collection

from agent_with_memory.documents import Event, Fact, to_event, to_fact
from agent_with_memory.forgetting import Forgetting, Forgotten, Preview
from agent_with_memory.queries import current, newest, own_event
from agent_with_memory.saver import ForgettingSaver
from agent_with_memory.search import Search
from agent_with_memory.thread_ids import make_thread_id
from agent_with_memory.thread_keys import RUN, Run, ThreadKeys
from agent_with_memory.time_limits import patience
from agent_with_memory.turn import Turn


class Memory:
    """Everything stored about a user, in one collection of events and facts.

    What happens during a turn is not here: `MemoryMiddleware` does that, through a `Turn`.

    `embeddings` decides how recall finds old facts. By default it searches for the words of the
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
        gives only the newest facts, and slows down as the collection grows.
        """
        newest_first = [("current_since", DESCENDING), ("_id", DESCENDING)]
        self._collection.create_index(["user", "kind", "current", *newest_first])
        self._collection.create_index("changes.replaced_by")
        self._collection.create_index("source")
        self._collection.create_index(["user", "conversation", "role", "time", "began"])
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

    def current_facts(self, user: str) -> list[Fact]:
        """All the user's current facts, the last to become current first."""
        found = newest(self._collection, current(user), "current_since")
        return [to_fact(fact) for fact in found]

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
        said = {"kind": "event", "user": user, "conversation": conversation}
        return [to_event(event) for event in self._collection.find(said).sort("time", ASCENDING)]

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

    def _turn(self, config: RunnableConfig) -> Turn:
        """For `MemoryMiddleware`: what the turn that runs with this config reads and stores.

        `saver` has put the run in the config, with the thread key that it began with.
        """
        run = config["configurable"].get(RUN)
        if isinstance(run, Run) and run.memory == self._collection.full_name:
            # The saver refuses this too, but often only when the model or a tool has run.
            run.refuse_branch()
            return Turn(self._collection, self._search, self._keys, run)
        raise ValueError(
            "This agent does not use the saver of its Memory, so nothing could be forgotten. "
            "Create the agent with checkpointer=memory.saver(), also if another graph calls it. If "
            "that one has another Memory, call the agent with memory.config(user, conversation) "
            "alone, because LangGraph takes the saver from the config of the caller."
        )

    def _turn_of(self, user: str, message_id: str) -> Turn:
        """For `MemoryMiddleware.extract`: the same outside a run, for a message that is stored."""
        # First: it finishes a killed forget, and the message may go with that.
        self._keys.begin(user)
        conversation = own_event(self._collection, user, message_id)["conversation"]
        run = self._keys.begin_run(make_thread_id(user, conversation))
        return Turn(self._collection, self._search, self._keys, run)

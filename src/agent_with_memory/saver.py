"""Where a user's LangGraph threads are stored, and how a forget leaves them all behind at once.

LangGraph writes checkpoints at any moment of a run, the last one after every hook, so nobody can
wait until a run has written its last. Instead each user has a thread key. Their threads are stored
under it, and a forget changes it. A run that began earlier still writes under the old key, where no
one reads, and every other write of text needs the key that its run began with.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from itertools import batched
from typing import Any

import pymongo
from bson import ObjectId
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.checkpoint.serde.types import INTERRUPT
from pymongo import ReadPreference
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

type Document = dict[str, Any]

CHECKPOINTS, WRITES = "checkpoints", "checkpoint_writes"
# Where a run keeps its `Run`, in LangGraph's config for it. Every node and sub-graph gets it too.
RUN = "agent_with_memory_run"
# How long a call may wait for another process, in seconds.
PATIENCE = 5
# How many documents or threads are deleted at once.
BATCH = 1000


class ForgottenError(RuntimeError):
    """Something was forgotten since this turn began, so nothing more of the turn is stored."""


@dataclass(frozen=True)
class Run:
    """What one run of the graph began with."""

    memory: str  # The collection that the key belongs to.
    user: str
    conversation: str
    key: str
    forgotten: frozenset[str]  # The ids of the messages and replies that this user has deleted.


class ThreadKeys:
    """The thread key of each user, and what depends on it.

    It is in a document of its own for each user, in the same collection as the events. An event's
    id is a string that callers choose, so this one has an id that is not a string.
    """

    def __init__(self, collection: Collection[Document]) -> None:
        self._collection = collection
        self._database = collection.database.with_options(read_preference=ReadPreference.PRIMARY)

    def saver(self, ttl: int | None) -> MongoDBSaver:
        return ForgettingSaver(self, self._database.client, self._database.name, ttl)

    def begin(self, user: str) -> str:
        """The user's key, for something that begins now.

        First deletes what a forget left behind, in case its process died.
        """
        while (document := self._document(user)) is None or "threads_left" in document:
            if document is None:
                new = {"kind": "user", "key": str(ObjectId())}
                self._collection.update_one(_of(user), {"$setOnInsert": new}, upsert=True)
            else:
                self.clear(user)
        return str(document["key"])

    def begin_run(self, thread_id: str | None) -> Run:
        user, conversation = owner(thread_id)
        key = self.begin(user)
        # Read after the key. If there is a forget in between, the key is old and the run is void.
        markers = self._collection.find({"user": user, "kind": "forgotten"}, {"_id": 1})
        forgotten = frozenset(marker["_id"] for marker in markers)
        return Run(self._collection.full_name, user, conversation, key, forgotten)

    def is_current(self, run: Run) -> bool:
        document = self._document(run.user)
        return document is not None and document["key"] == run.key

    def write(self, user: str, key: str, changes: Callable[[], object]) -> None:
        """Make the changes, all or none. Raises if something was forgotten since `key` was read."""

        def steps() -> None:
            changes()
            # Counted, because MongoDB lets only one of two transactions commit if both change a
            # document, and a forget changes this one too. Last, because a process that dies here
            # blocks the user until MongoDB gives its transaction up.
            count = {"$inc": {"writes": 1}}
            if not self._collection.update_one({**_of(user), "key": key}, count).matched_count:
                raise ForgottenError(
                    "Something was forgotten while this turn ran, so the turn is not stored. "
                    "Send the message again."
                )

        with patience():
            self.transaction(steps)

    def hold(self, user: str) -> None:
        """Let nobody else write for the user until this transaction ends.

        Outside of a transaction it only waits until nobody else holds them. It does nothing for a
        user without a document, of whom nothing is stored.
        """
        self._collection.update_one(_of(user), {"$inc": {"writes": 1}})

    def change(self, user: str, *, leaving: bool = False) -> None:
        """Leave all the user's threads behind, and refuse every turn that runs. `clear` comes next.

        `leaving` says that everything of the user goes. Their document stays until the rest is
        deleted, because nothing else would tell that there is any.
        """
        marks = {"threads_left": True, **({"leaving": True} if leaving else {})}
        new = {"kind": "user", "key": str(ObjectId()), **marks}
        self._collection.update_one(_of(user), {"$set": new}, upsert=True)

    def transaction[T](self, steps: Callable[[], T]) -> T:
        """Take all the steps, or none. They run again if another process gets in between."""
        client = self._database.client
        with client.start_session() as session, session.bind(end_session=False):
            primary = ReadPreference.PRIMARY
            return session.with_transaction(lambda _: steps(), read_preference=primary)

    def clear(self, user: str) -> None:
        """Delete the user's threads that are not under their key, and all the rest if they leave.

        Anyone may do this at any time, and two may do it at once. What a forget leaves behind while
        this runs may still be there afterwards, and the user's document says so.
        """
        stored = {
            thread["_id"]
            for name in (CHECKPOINTS, WRITES)
            for thread in self._database[name].aggregate(
                [{"$match": _threads_of(user)}, {"$group": {"_id": "$thread_id"}}]
            )
        }
        # Read after the threads: then one that begins under a newer key cannot be among them.
        document = self._document(user)
        key = document and document["key"]
        leaving = document is not None and "leaving" in document
        if leaving:
            self._delete_all(user, str(key))
        left = [thread_id for thread_id in stored if not key or not thread_id.endswith(key)]
        for some in batched(left, BATCH):
            for name in (CHECKPOINTS, WRITES):
                self._database[name].delete_many({"thread_id": {"$in": some}})
        # Only under this key: a newer forget has left threads that are not in the list.
        cleared = {**_of(user), "key": key}
        with patience():
            if leaving:
                self._collection.delete_one(cleared)
            else:
                self._collection.update_one(cleared, {"$unset": {"threads_left": True}})

    def _delete_all(self, user: str, key: str) -> None:
        """Delete everything but the threads, in parts: MongoDB ends a transaction that is long."""
        ids = [document["_id"] for document in self._collection.find({"user": user}, {"_id": 1})]
        # Only under this key. A user who is back has a new one, and maybe a message with an old id.
        with suppress(ForgottenError):
            for some in batched(ids, BATCH):
                those = {"user": user, "_id": {"$in": some}}
                self.write(user, key, partial(self._collection.delete_many, those))

    def is_leaving(self, user: str) -> bool:
        document = self._document(user)
        return document is not None and "leaving" in document

    def waiting(self, user: str) -> tuple[str, ...]:
        """The user's conversations in which a turn waits for approval."""
        document = self._document(user)
        if document is None:
            return ()
        asked = {**_threads_of(user), "checkpoint_ns": "", "channel": INTERRUPT}
        writes = self._database[WRITES].find(asked, {"thread_id": 1, "checkpoint_id": 1})
        # Under an older key there is nothing to go on with.
        paused = {
            (write["thread_id"], write["checkpoint_id"])
            for write in writes
            if write["thread_id"].endswith(document["key"])
        }
        # Once a turn goes on, a newer checkpoint follows the one that it waited at.
        threads = {"thread_id": {"$in": [thread for thread, _ in paused]}, "checkpoint_ns": ""}
        newest = {"_id": "$thread_id", "checkpoint": {"$max": "$checkpoint_id"}}
        found = self._database[CHECKPOINTS].aggregate([{"$match": threads}, {"$group": newest}])
        return tuple(
            owner(_own_id(thread["_id"]))[1]
            for thread in found
            if (thread["_id"], thread["checkpoint"]) in paused
        )

    def _document(self, user: str) -> Document | None:
        return self._collection.find_one(_of(user))


class ForgettingSaver(MongoDBSaver):
    """A MongoDBSaver that stores each thread under its user's thread key.

    Callers see their own thread ids. What a user has forgotten is not stored again, even if the
    caller sends it.
    """

    def __init__(self, keys: ThreadKeys, client: Any, database: str, ttl: int | None) -> None:
        super().__init__(client, database, CHECKPOINTS, WRITES, ttl)
        self._keys = keys

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """LangGraph calls this first in every run, and hands the same config to what follows."""
        settings = config["configurable"]
        thread_id = settings.get("thread_id")
        # A sub-graph goes on with the key of the run it is part of, also after a forget. But a tool
        # may call an agent for another thread with its own config, and the `Run` is still in there.
        run = settings.get(RUN) if settings.get("checkpoint_ns") else None
        if run is None or make_thread_id(run.user, run.conversation) != thread_id:
            settings[RUN] = self._keys.begin_run(thread_id)
        found = super().get_tuple(_stored(config))
        return found and _given_back(found)

    def list(self, config: RunnableConfig | None, **options: Any) -> Iterator[CheckpointTuple]:
        if config is not None:
            config = _named(config, self._stored_id(config["configurable"]["thread_id"]))
        return (_given_back(found) for found in super().list(config, **options))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        values = _without(checkpoint["channel_values"], config["configurable"][RUN].forgotten)
        kept: Checkpoint = {**checkpoint, "channel_values": values}
        saved = super().put(_stored(config), kept, metadata, new_versions)
        self._take_back_if_forgotten(config)
        return _named(saved, config["configurable"]["thread_id"])

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        forgotten = config["configurable"][RUN].forgotten
        kept = [(channel, _without(value, forgotten)) for channel, value in writes]
        super().put_writes(_stored(config), kept, task_id, task_path)
        self._take_back_if_forgotten(config)

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(self._stored_id(thread_id))

    def _stored_id(self, thread_id: str) -> str:
        user, _ = owner(thread_id)
        return thread_id + self._keys.begin(user)

    def _take_back_if_forgotten(self, config: RunnableConfig) -> None:
        """After every write: the forget may have cleared the old threads before it."""
        if not self._keys.is_current(config["configurable"][RUN]):
            super().delete_thread(_stored(config)["configurable"]["thread_id"])


@contextmanager
def within(seconds: float, advice: str) -> Iterator[None]:
    """Give up after so many seconds, with an error that says what to do."""
    try:
        with pymongo.timeout(seconds):
            yield
    except PyMongoError as error:
        if not error.timeout:
            raise
        raise TimeoutError(
            f"MongoDB did not finish within {seconds} seconds. {advice} ({error})"
        ) from error


@contextmanager
def patience() -> Iterator[None]:
    advice = (
        "Try again in a minute: if something was being forgotten, or a process was killed while it "
        "wrote for this user, that is over then."
    )
    with within(PATIENCE, advice):
        yield


def make_thread_id(user: str, conversation: str) -> str:
    """JSON quotes both names, so no two pairs share an id, whatever characters they contain."""
    if not all(isinstance(name, str) and name for name in (user, conversation)):
        raise ValueError("Memory needs a user and a conversation, both non-empty strings.")
    return json.dumps([user, conversation])


def owner(thread_id: str | None) -> tuple[str, str]:
    """The user and conversation behind a thread id. Refuses an id `make_thread_id` did not make."""
    try:
        user, conversation = json.loads(thread_id or "")
        # Encoded again, because other JSON could name the same pair with a different thread.
        if make_thread_id(user, conversation) == thread_id:
            return user, conversation
    except (TypeError, ValueError):
        pass
    raise ValueError(
        f"Thread id {thread_id!r} was not made by Memory. "
        "Call the agent with memory.config(user, conversation)."
    )


def _of(user: str) -> Document:
    return {"_id": {"user": user}}


def _threads_of(user: str) -> Document:
    begins = json.dumps([user]).removesuffix("]") + ", "
    # What follows is a quoted name, and a quotation mark sorts before "~".
    return {"thread_id": {"$gte": begins, "$lt": begins + "~"}}


def _stored(config: RunnableConfig) -> RunnableConfig:
    """The config with the thread id under which MongoDB has the thread."""
    settings = config["configurable"]
    return _named(config, settings["thread_id"] + settings[RUN].key)


def _given_back(found: CheckpointTuple) -> CheckpointTuple:
    """What was found, with the caller's thread id again."""
    thread_id = _own_id(found.config["configurable"]["thread_id"])
    parent = found.parent_config and _named(found.parent_config, thread_id)
    return found._replace(config=_named(found.config, thread_id), parent_config=parent)


def _own_id(stored_id: str) -> str:
    """The thread id without the key that `_stored` put after it."""
    return stored_id[: stored_id.rindex("]") + 1]


def _named(config: RunnableConfig, thread_id: str) -> RunnableConfig:
    return {**config, "configurable": {**config["configurable"], "thread_id": thread_id}}


def _without(value: Any, forgotten: frozenset[str]) -> Any:
    """The value of a channel without the messages that were forgotten."""
    if not forgotten:
        return value
    if isinstance(value, list):
        return [message for message in value if not _is_one_of(forgotten, message)]
    if _is_one_of(forgotten, value):
        return []
    if isinstance(value, dict):  # The input of a run: a value for each channel.
        return {channel: _without(inner, forgotten) for channel, inner in value.items()}
    return value


def _is_one_of(ids: frozenset[str], message: Any) -> bool:
    """Callers may send a message as an object or as a dictionary."""
    id = message.get("id") if isinstance(message, dict) else getattr(message, "id", None)
    return isinstance(id, str) and id in ids

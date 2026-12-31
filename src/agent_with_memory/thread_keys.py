"""The thread key of each user, and how a forget leaves all their LangGraph threads behind at once.

LangGraph writes checkpoints at any moment of a run, the last one after every hook, so nobody can
wait until a run has written its last. Instead each user has a thread key. Their threads are stored
under it, and a forget changes it. A run that began earlier still writes under the old key, where no
one reads, and every other write of text needs the key that its run began with.

What a forget leaves is deleted here too, and for `forget_user` that is everything of the user. It
is not in `forgetting.py`, because whoever comes next has to finish it if the process dies, and that
is often the saver, which asks for the key when a run begins.
"""

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from itertools import batched

from bson import ObjectId
from langgraph.checkpoint.serde.types import INTERRUPT
from pymongo import ReadPreference, WriteConcern
from pymongo.collection import Collection
from pymongo.read_concern import ReadConcern

from agent_with_memory.documents import Document
from agent_with_memory.thread_ids import own_id, owner, threads_of
from agent_with_memory.time_limits import patience

CHECKPOINTS, WRITES = "checkpoints", "checkpoint_writes"
# Where a run keeps its `Run`, in LangGraph's config for it. Every node and sub-graph gets it too.
RUN = "agent_with_memory_run"
# How many documents or threads are deleted at once.
BATCH = 1000


FORGOTTEN = (
    "Something was forgotten meanwhile, so this stopped here. Send the message again, or call "
    "again. What tools that ran have done is not undone."
)
NO_BRANCHES = (
    "A conversation has no branches, so nothing goes on from an earlier checkpoint. Call the agent "
    "without the checkpoint id, or in a new conversation."
)


class ForgottenError(RuntimeError):
    """Something was forgotten since this turn began.

    Nothing more of the turn is stored, and it calls no further model or tool.
    """


# Each run is its own key in the middleware's cache, also if another began with the same.
@dataclass(frozen=True, eq=False)
class Run:
    """What one run of the graph began with."""

    memory: str  # The collection that the key belongs to.
    user: str
    conversation: str
    key: str
    forgotten: frozenset[str]  # The ids of the messages and replies that this user has deleted.
    began: datetime  # By the clock of MongoDB, because those of two servers differ.
    forgot: datetime | None = None  # When the user last forgot something, by MongoDB's clock.
    from_earlier: bool = False  # Whether the caller named a checkpoint that is not the newest.

    def refuse_branch(self) -> None:
        if self.from_earlier:
            raise ValueError(NO_BRANCHES)


class ThreadKeys:
    """The thread key of each user, and what depends on it.

    It is in a document of its own for each user, in the same collection as the events. An event's
    id is a string that callers choose, so this one has an id that is not a string.
    """

    def __init__(self, collection: Collection[Document]) -> None:
        self._collection = collection
        # For the threads. A majority, because `threads_left` goes once they are deleted.
        self._database = collection.database.with_options(
            read_preference=ReadPreference.PRIMARY,
            write_concern=WriteConcern("majority"),
            read_concern=ReadConcern(),
        )

    def begin(self, user: str) -> str:
        """The user's key, for something that begins now.

        First deletes what a forget left behind, in case its process died.
        """
        return str(self._begin(user)["key"])

    def key_of(self, user: str) -> str | None:
        """As `begin`, but None for a user of whom nothing is stored, and nothing is created."""
        document = self._finished(user)
        return None if document is None else str(document["key"])

    def _begin(self, user: str) -> Document:
        while (document := self._finished(user)) is None:
            new = {"kind": "user", "key": str(ObjectId())}
            self._collection.update_one(_of(user), {"$setOnInsert": new}, upsert=True)
        return document

    def _finished(self, user: str) -> Document | None:
        """The user's document, once nothing that a forget left is there."""
        while (document := self._document(user)) is not None and "threads_left" in document:
            self.clear(user)
        return document

    def begin_run(self, thread_id: str | None) -> Run:
        user, conversation = owner(thread_id)
        return self._run(user, conversation, self._begin(user))

    def join_run(self, thread_id: str) -> Run | None:
        """As `begin_run`, but None for a user of whom nothing is stored, and nothing is created."""
        user, conversation = owner(thread_id)
        document = self._finished(user)
        return None if document is None else self._run(user, conversation, document)

    def _run(self, user: str, conversation: str, document: Document) -> Run:
        # Read after the key. If there is a forget in between, the key is old and the run is void.
        markers = self._collection.find({"user": user, "kind": "forgotten"}, {"_id": 1})
        forgotten = frozenset(marker["_id"] for marker in markers)
        key, now = str(document["key"]), document["now"]
        memory, forgot = self._collection.full_name, document.get("forgot_at")
        return Run(memory, user, conversation, key, forgotten, now, forgot)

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
                raise ForgottenError(FORGOTTEN)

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
        # The time is for the retries: they take nothing that was said before it.
        forget = {"$set": new, "$currentDate": {"forgot_at": True}}
        self._collection.update_one(_of(user), forget, upsert=True)

    def transaction[T](self, steps: Callable[[], T]) -> T:
        """Take all the steps, or none. They run again if another process gets in between."""
        client = self._database.client
        with client.start_session() as session, session.bind(end_session=False):
            # A majority, or a failover could undo a forget. Else both concerns are the client's.
            read, write = ReadConcern("majority"), WriteConcern("majority")
            return session.with_transaction(lambda _: steps(), read, write, ReadPreference.PRIMARY)

    def clear(self, user: str) -> None:
        """Delete the user's threads that are not under their key, and all the rest if they leave.

        Anyone may do this at any time, and two may do it at once. What a forget leaves behind while
        this runs may still be there afterwards, and the user's document says so.
        """
        stored = {
            thread["_id"]
            for name in (CHECKPOINTS, WRITES)
            for thread in self._database[name].aggregate(
                [{"$match": threads_of(user)}, {"$group": {"_id": "$thread_id"}}]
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
        asked = {**threads_of(user), "checkpoint_ns": "", "channel": INTERRUPT}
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
            owner(own_id(thread["_id"]))[1]
            for thread in found
            if (thread["_id"], thread["checkpoint"]) in paused
        )

    def _document(self, user: str) -> Document | None:
        fields = {"key": 1, "threads_left": 1, "leaving": 1, "forgot_at": 1, "now": "$$NOW"}
        return self._collection.find_one(_of(user), fields)


def _of(user: str) -> Document:
    return {"_id": {"user": user}}

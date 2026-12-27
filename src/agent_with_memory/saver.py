"""The checkpointer that `memory.saver()` gives. `thread_keys.py` says why it is one of our own."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
)
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.checkpoint.serde.types import RESUME
from langgraph.types import Overwrite

from agent_with_memory.thread_ids import make_thread_id, own_id, owner
from agent_with_memory.thread_keys import CHECKPOINTS, RUN, WRITES, ThreadKeys

NO_TURN = (
    "There is no turn to go on with. It has its reply already, a newer message took its place, or "
    "it could not begin. Send the message again only if it has no reply and still needs one."
)


class ForgettingSaver(MongoDBSaver):
    """A MongoDBSaver that stores each thread under its user's thread key.

    Callers see their own thread ids. What a user has forgotten is not stored again, even if the
    caller sends it.
    """

    def __init__(self, keys: ThreadKeys, client: Any, database: str, ttl: int | None) -> None:
        super().__init__(client, database, CHECKPOINTS, WRITES, ttl)
        self._keys = keys
        # Reads the threads under the ids that MongoDB has, and begins no run.
        self._plain = MongoDBSaver(client, database, CHECKPOINTS, WRITES, ttl)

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
        if (named := settings.get("checkpoint_id")) and not settings.get("checkpoint_ns"):
            newest = super().get_tuple(_with(_stored(config), checkpoint_id=None))
            if newest is None or newest.checkpoint["id"] != named:
                # Only noted, because this may be a call that just reads the old state.
                settings[RUN] = replace(settings[RUN], from_earlier=True)
        return found and _given_back(found)

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        """LangGraph reads ancestors here, one by one, for a channel such as Deep Agents' messages.

        None of them begins a run, so they are read without what `get_tuple` asks for one.
        """
        return self._plain.get_delta_channel_history(config=self._keyed(config), channels=channels)

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        config = self._keyed(config)
        return await self._plain.aget_delta_channel_history(config=config, channels=channels)

    def _keyed(self, config: RunnableConfig) -> RunnableConfig:
        """The config of the run has its `Run`. That of `get_state` has none."""
        if RUN in config["configurable"]:
            return _stored(config)
        return _with(config, thread_id=self._stored_id(config["configurable"]["thread_id"]))

    def list(self, config: RunnableConfig | None, **options: Any) -> Iterator[CheckpointTuple]:
        if config is not None:
            config = _with(config, thread_id=self._stored_id(config["configurable"]["thread_id"]))
        return (_given_back(found) for found in super().list(config, **options))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        config["configurable"][RUN].refuse_branch()
        values = _without(checkpoint["channel_values"], config["configurable"][RUN].forgotten)
        kept: Checkpoint = {**checkpoint, "channel_values": values}
        saved = super().put(_stored(config), kept, metadata, new_versions)
        self._take_back_if_forgotten(config)
        return _with(saved, thread_id=config["configurable"]["thread_id"])

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        config["configurable"][RUN].refuse_branch()
        if any(channel == RESUME for channel, _ in writes):
            self._refuse_if_complete(config)
        forgotten = config["configurable"][RUN].forgotten
        kept = [(channel, _without(value, forgotten)) for channel, value in writes]
        super().put_writes(_stored(config), kept, task_id, task_path)
        self._take_back_if_forgotten(config)

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(self._stored_id(thread_id))

    def _stored_id(self, thread_id: str) -> str:
        user, _ = owner(thread_id)
        return thread_id + self._keys.begin(user)

    def _refuse_if_complete(self, config: RunnableConfig) -> None:
        """An answer, such as an approval, came to a thread whose last turn already has its reply.

        LangGraph would run nothing and say nothing, so no hook of the middleware could refuse it.
        """
        found = super().get_tuple(_stored(config))
        # `asked` is the middleware's: the messages of the last turn, until their reply is stored.
        if found and found.checkpoint["channel_values"].get("asked") == []:
            raise ValueError(NO_TURN)

    def _take_back_if_forgotten(self, config: RunnableConfig) -> None:
        """After every write: the forget may have cleared the old threads before it."""
        if not self._keys.is_current(config["configurable"][RUN]):
            super().delete_thread(_stored(config)["configurable"]["thread_id"])


def _stored(config: RunnableConfig) -> RunnableConfig:
    """The config with the thread id under which MongoDB has the thread."""
    settings = config["configurable"]
    return _with(config, thread_id=settings["thread_id"] + settings[RUN].key)


def _given_back(found: CheckpointTuple) -> CheckpointTuple:
    """What was found, with the caller's thread id again."""
    thread_id = own_id(found.config["configurable"]["thread_id"])
    parent = found.parent_config and _with(found.parent_config, thread_id=thread_id)
    return found._replace(config=_with(found.config, thread_id=thread_id), parent_config=parent)


def _with(config: RunnableConfig, **settings: Any) -> RunnableConfig:
    return {**config, "configurable": {**config["configurable"], **settings}}


def _without(value: Any, forgotten: frozenset[str]) -> Any:
    """The value of a channel without the messages that were forgotten."""
    if not forgotten:
        return value
    if isinstance(value, Overwrite):
        return Overwrite(_without(value.value, forgotten))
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

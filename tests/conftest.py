"""One seam: a real agent and a real MongoDB. The model, extractor and embeddings are scripted."""

import os
import re
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command
from pydantic import Field
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, OperationFailure

from agent_with_memory import Extractor, Fact, Memory, NewFact, UserMemoryMiddleware
from agent_with_memory.turn import Turn

MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true")

type Document = dict[str, Any]


class ScriptedModel(GenericFakeChatModel):
    """Plays back replies and keeps every request it was sent."""

    requests: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, AIMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.requests.append(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)

    @property
    def last_request(self) -> str:
        return "\n".join(message.text for message in self.requests[-1])


class ToolThenReply(ScriptedModel):
    """Calls its one tool, then replies, for turns that run beside each other."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.requests.append(messages)
        call = {"name": "look", "args": {}, "id": "1"}
        looked = isinstance(messages[-1], ToolMessage)
        reply = AIMessage("Done.") if looked else AIMessage("", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=reply)])


@tool
def weather() -> str:
    """Look up the weather."""
    return "TOOL RESULT"


def down(*replies: AIMessage | str) -> Iterator[AIMessage | str]:
    """The replies of a model that stops working after these."""
    yield from replies
    raise RuntimeError("the model is down")


LOOK_UP = AIMessage("LET ME LOOK", tool_calls=[{"name": "weather", "args": {}, "id": "1"}])


class Nudge(AgentMiddleware[Any, Any, Any]):
    """Speaks as the user in the middle of a turn, as other middleware may."""

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"messages": [HumanMessage("Be brief.")]}


def ask_first() -> HumanInTheLoopMiddleware[Any, Any, Any]:
    """Pauses a turn before it looks up the weather."""
    return HumanInTheLoopMiddleware(interrupt_on={"weather": True})


def scripted_extractor(
    message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
) -> list[NewFact]:
    """Knows that a user lives in one place and may have many pets."""
    match message.removesuffix(".").split():
        case ["I", "live", "in", city]:
            homes = (fact.id for fact in current_facts if fact.text.startswith("Lives in"))
            return [NewFact(f"Lives in {city}", replaces=tuple(homes))]
        case ["I", "have", "a", pet]:
            return [NewFact(f"Has a {pet}")]
    return []


class Meanings(Embeddings):
    """Vectors that are close when two texts are about the same thing, whatever words they use."""

    TOPICS = ("dinner eat paella shellfish", "umbrella rain weather")

    def embed_query(self, text: str) -> list[float]:
        words = set(re.findall(r"\w+", text.lower()))
        return [0.1, *(float(len(words & set(topic.split()))) for topic in self.TOPICS)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        assert all(text.strip() for text in texts), "providers refuse an empty text"
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def fusion_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A MongoDB that refuses `$rankFusion`, as the 8.0.40 image does."""
    aggregate = Collection.aggregate

    def refuses(collection: Any, pipeline: list[Document], *args: Any, **kwargs: Any) -> Any:
        if "$rankFusion" in pipeline[0]:
            said = {"codeName": "QueryFeatureNotAllowed"}
            raise OperationFailure("$rankFusion is not allowed", 224, said)
        return aggregate(collection, pipeline, *args, **kwargs)

    monkeypatch.setattr(Collection, "aggregate", refuses)


@pytest.fixture(scope="session")
def client() -> Iterator[MongoClient[Document]]:
    with MongoClient[Document](MONGODB_URI, serverSelectionTimeoutMS=3000) as client:
        try:
            client.admin.command("ping")
        except ConnectionFailure:
            pytest.exit("MongoDB is not reachable. Start it: docker compose up -d --wait", 1)
        yield client


@pytest.fixture(scope="session")
def indexed(client: MongoClient[Document]) -> Database[Document]:
    """The test database with its indexes, which take seconds to build and so are built once."""
    db = client["agent_with_memory_test"]
    memory = Memory(db["memory"], Meanings())
    try:
        memory.create_indexes()
    except OperationFailure:  # The definitions have changed since the last run.
        db["memory"].drop()
        memory.create_indexes()
    return db


@pytest.fixture
def db(indexed: Database[Document]) -> Database[Document]:
    """The test database, emptied before each test."""
    db = indexed
    db.drop_collection("system.profile")  # A test that profiles leaves it, and it is read-only.
    for name in db.list_collection_names():
        db[name].delete_many({})
    return db


@pytest.fixture
def memory(db: Database[Document]) -> Memory:
    return Memory(db["memory"])


class Chat:
    """An agent with memory, spoken to as a user in a conversation."""

    def __init__(self, memory: Memory, saver: MongoDBSaver | None = None) -> None:
        self.memory = memory
        self.saver = saver or memory.saver()
        self.use()

    def use(
        self,
        extractor: Extractor = scripted_extractor,
        replies: Iterable[AIMessage | str] = ("ok",) * 9,
        tools: Sequence[BaseTool] = (),
        others: Sequence[AgentMiddleware[Any, Any, Any]] = (),
        system_prompt: str | None = None,
    ) -> None:
        self.model = ScriptedModel(messages=iter(replies))
        self.agent = create_agent(
            self.model,
            tools,
            middleware=[UserMemoryMiddleware(self.memory, extractor), *others],
            checkpointer=self.saver,
            system_prompt=system_prompt,
        )

    def say(
        self,
        said: str | HumanMessage | Sequence[AnyMessage],
        user: str = "alice",
        conversation: str = "first",
    ) -> dict[str, Any]:
        if isinstance(said, str):
            said = HumanMessage(said)
        messages: list[AnyMessage | dict[str, Any]] = (
            [said] if isinstance(said, HumanMessage) else [*said]
        )
        result: dict[str, Any] = self.agent.invoke(
            {"messages": messages}, self.memory.config(user, conversation)
        )
        return result

    def fail(
        self,
        said: str | HumanMessage | Sequence[AnyMessage],
        user: str = "alice",
        conversation: str = "first",
    ) -> None:
        """Say something while the model is down. Afterwards it is up again."""
        self.use(replies=down())
        with pytest.raises(RuntimeError, match="the model is down"):
            self.say(said, user, conversation)
        self.use()

    def recalled(self, text: str = "Hello", user: str = "alice") -> list[str]:
        """The memories that the model is sent with this message, without their dates."""
        self.say(text, user, conversation="asking")
        return re.findall(r"^- \S+ \S+ UTC.*?: (.*)$", self.model.last_request, re.MULTILINE)


def extract(chat: Chat, message_id: str, *facts: NewFact, user: str = "alice") -> None:
    """Extract from a stored message again, and find these facts in it."""
    UserMemoryMiddleware(chat.memory, lambda message, **context: facts).extract(user, message_id)


def turn_of(memory: Memory, user: str = "alice", conversation: str = "first") -> Turn:
    """A turn that begins now, as the middleware gets it, for what an agent cannot show."""
    config = memory.config(user, conversation)
    memory.saver().get_tuple(config)  # LangGraph does this when a run begins.
    return memory._turn(config)


def approve(chat: Chat, conversation: str) -> None:
    """Let alice's paused turn go on."""
    decision = Command[Any](resume={"decisions": [{"type": "approve"}]})
    chat.agent.invoke(decision, chat.memory.config("alice", conversation))


@contextmanager
def profiled(db: Database[Document], collection: str = "memory") -> Iterator[list[Document]]:
    """What MongoDB did for each operation in the block: its plan, and how much it read."""
    operations: list[Document] = []
    db.command("profile", 2)
    try:
        yield operations
    finally:
        db.command("profile", 0)
        operations.extend(db["system.profile"].find({"ns": f"{db.name}.{collection}"}))


def wait_until(condition: Callable[[], object]) -> None:
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "it did not happen within 30 seconds"
        time.sleep(0.05)


def wait_for_search(db: Database[Document]) -> None:
    """Wait until search has caught up with every write so far.

    The indexes apply writes in order, so when they hold this marker they hold all before it.
    """
    marker, vector = uuid.uuid4().hex, [1.0, 1.0, 1.0]
    db["memory"].insert_one({"user": marker, "embedding": vector})
    by_user = {"index": "memory_text", "equals": {"path": "user", "value": marker}}
    by_vector = {
        "index": "memory_vector",
        "path": "embedding",
        "queryVector": vector,
        "filter": {"user": marker},
        "exact": True,
        "limit": 1,
    }
    wait_until(lambda: list(db["memory"].aggregate([{"$search": by_user}])))
    wait_until(lambda: list(db["memory"].aggregate([{"$vectorSearch": by_vector}])))


@pytest.fixture
def chat(memory: Memory) -> Chat:
    return Chat(memory)

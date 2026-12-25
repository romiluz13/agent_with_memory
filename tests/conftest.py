"""One seam: a real agent and a real MongoDB, with the model and the extractor scripted."""

import os
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.mongodb import MongoDBSaver
from pydantic import Field
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import ConnectionFailure

from agent_with_memory import Extractor, Fact, Memory, MemoryMiddleware, NewFact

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


@pytest.fixture(scope="session")
def client() -> Iterator[MongoClient[Document]]:
    with MongoClient[Document](MONGODB_URI, serverSelectionTimeoutMS=3000) as client:
        try:
            client.admin.command("ping")
        except ConnectionFailure:
            pytest.exit("MongoDB is not reachable. Start it: docker compose up -d --wait", 1)
        yield client


@pytest.fixture
def db(client: MongoClient[Document]) -> Database[Document]:
    """One database, emptied before each test."""
    db = client["agent_with_memory_test"]
    for name in db.list_collection_names():
        db[name].delete_many({})
    return db


@pytest.fixture
def memory(db: Database[Document]) -> Memory:
    return Memory(db["memory"])


class Chat:
    """An agent with memory, spoken to as a user in a conversation."""

    def __init__(self, memory: Memory, saver: MongoDBSaver) -> None:
        self.memory = memory
        self.saver = saver
        self.use()

    def use(
        self,
        extractor: Extractor = scripted_extractor,
        replies: Iterable[AIMessage | str] = ("ok",) * 9,
        tools: Sequence[BaseTool] = (),
        others: Sequence[AgentMiddleware[Any, Any, Any]] = (),
    ) -> None:
        self.model = ScriptedModel(messages=iter(replies))
        self.agent = create_agent(
            self.model,
            tools,
            middleware=[MemoryMiddleware(self.memory, extractor), *others],
            checkpointer=self.saver,
        )

    def say(
        self, text: str | HumanMessage, user: str = "alice", conversation: str = "first"
    ) -> dict[str, Any]:
        message = HumanMessage(text) if isinstance(text, str) else text
        result: dict[str, Any] = self.agent.invoke(
            {"messages": [message]}, self.memory.config(user, conversation)
        )
        return result


@pytest.fixture
def chat(memory: Memory, db: Database[Document]) -> Chat:
    return Chat(memory, MongoDBSaver(db.client, db.name))

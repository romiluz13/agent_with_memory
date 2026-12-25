"""The app streams, so the async path must do the same work and never block the event loop."""

import threading
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from conftest import (
    LOOK_UP,
    MONGODB_URI,
    Chat,
    Document,
    ask_first,
    down,
    scripted_extractor,
    weather,
)
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.monitoring import CommandListener

from agent_with_memory import Memory, NewFact


async def ainvoke(chat: Chat, said: str | HumanMessage, conversation: str) -> str:
    message = HumanMessage(said) if isinstance(said, str) else said
    result = await chat.agent.ainvoke(
        {"messages": [message]}, chat.memory.config("alice", conversation)
    )
    return str(result["messages"][-1].text)


async def astream(chat: Chat, said: str | HumanMessage, conversation: str) -> str:
    message = HumanMessage(said) if isinstance(said, str) else said
    stream = chat.agent.astream(
        {"messages": [message]},
        chat.memory.config("alice", conversation),
        stream_mode="messages",
        version="v2",
    )
    return "".join([part["data"][0].text async for part in stream if part["type"] == "messages"])


class ThreadRecorder(CommandListener):
    """Notes the thread of every command sent to MongoDB."""

    def __init__(self) -> None:
        self.threads: set[int] = set()

    def started(self, event: Any) -> None:
        self.threads.add(threading.get_ident())

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


@pytest.mark.parametrize("ask", [ainvoke, astream])
async def test_async_callers_get_memory_without_blocking_the_event_loop(
    db: Database[Document], ask: Callable[[Chat, str, str], Awaitable[str]]
) -> None:
    mongodb, extraction = ThreadRecorder(), set()

    def extractor(message: str, **context: Any) -> list[NewFact]:
        extraction.add(threading.get_ident())
        return scripted_extractor(message, **context)

    with MongoClient[Document](MONGODB_URI, event_listeners=[mongodb]) as client:
        chat = Chat(Memory(client[db.name]["memory"]), MongoDBSaver(client, db.name))
        chat.use(extractor, ["Nice city.", "Try the bistro."])
        mongodb.threads.clear()

        await ask(chat, "I live in Paris.", "first")
        reply = await ask(chat, "Where should I eat?", "second")

        assert mongodb.threads and extraction
        assert threading.get_ident() not in mongodb.threads | extraction
        assert "Lives in Paris" in chat.model.last_request
        assert reply == "Try the bistro."
        assert [(event.role, event.text) for event in chat.memory.events("alice", "second")] == [
            ("user", "Where should I eat?"),
            ("assistant", "Try the bistro."),
        ]


@pytest.mark.parametrize("ask", [ainvoke, astream])
async def test_async_callers_can_try_a_failed_turn_again(
    db: Database[Document], ask: Callable[[Chat, str | HumanMessage, str], Awaitable[str]]
) -> None:
    mongodb = ThreadRecorder()
    with MongoClient[Document](MONGODB_URI, event_listeners=[mongodb]) as client:
        chat = Chat(Memory(client[db.name]["memory"]), MongoDBSaver(client, db.name))
        await ask(chat, "Hello", "first")
        question = HumanMessage("Where should I eat?")
        chat.use(replies=down())
        with pytest.raises(RuntimeError, match="the model is down"):
            await ask(chat, question, "first")
        chat.use(replies=["ok", "Try the bistro."])
        await ask(chat, "I live in Paris.", "second")
        mongodb.threads.clear()

        reply = await ask(chat, question, "first")

        assert reply == "Try the bistro.", "the turns read back are not streamed"
        hello, ok, asked = chat.model.requests[-1]
        assert (hello.text, ok.text) == ("Hello", "ok")
        assert "Lives in Paris" in asked.text
        assert threading.get_ident() not in mongodb.threads


async def test_a_resumed_turn_reads_its_memories_without_blocking_the_event_loop(
    db: Database[Document],
) -> None:
    mongodb = ThreadRecorder()
    with MongoClient[Document](MONGODB_URI, event_listeners=[mongodb]) as client:
        chat = Chat(Memory(client[db.name]["memory"]), MongoDBSaver(client, db.name))
        await ainvoke(chat, "I live in Paris.", "first")
        chat.use(replies=[LOOK_UP, "Rain."], tools=[weather], others=[ask_first()])
        await ainvoke(chat, "Is it raining?", "second")
        mongodb.threads.clear()

        decision = Command[Any](resume={"decisions": [{"type": "approve"}]})
        await chat.agent.ainvoke(decision, chat.memory.config("alice", "second"))

        before, after = chat.model.requests
        assert "Lives in Paris" in before[0].text
        assert after[0] == before[0]
        assert threading.get_ident() not in mongodb.threads

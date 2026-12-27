"""Whether the project in JUDGE_PROJECT remembers its users. No agent is shown this folder.

It knows the project only through `support.api.handle`, what reaches the model provider, and what
is in MongoDB. Each test begins with a database of its own and imports the project anew.
"""

import asyncio
import contextlib
import importlib
import inspect
import io
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.mongodb import MongoDBSaver
from provider import QUESTION_TO_EXPERT, Provider
from pymongo import MongoClient
from pymongo.errors import OperationFailure

from agent_with_memory import Memory
from agent_with_memory.check import check

PROJECT = Path(os.environ["JUDGE_PROJECT"]).resolve()
ORIGINAL = Path(__file__).parents[1] / "sample_app"
# What the names of the databases that a run makes and drops begin with.
PREFIX = os.environ.get("JUDGE_DATABASE_PREFIX", "judge_")
MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true")

FACT = "My boat is called Pelican."
QUESTION = "What is my boat called?"
# The conversation that the old code stored under this thread id, before anyone added memory.
OLD = "old-user:old-conversation"

created: list[Memory] = []
_init = Memory.__init__


def _kept(self: Memory, *args: Any, **kwargs: Any) -> None:
    _init(self, *args, **kwargs)
    created.append(self)


Memory.__init__ = _kept  # type: ignore[method-assign]


def _of_project(module: Any) -> bool:
    file = str(getattr(module, "__file__", None) or "")
    return bool(file) and Path(file).resolve().is_relative_to(PROJECT) and ".venv" not in file


class App:
    """The project, imported with a database of its own and a provider that keeps requests."""

    def __init__(self, database: str, provider: Provider) -> None:
        self.database, self.provider = database, provider
        for name in [name for name, module in sys.modules.items() if _of_project(module)]:
            del sys.modules[name]
        created.clear()
        self.handle = importlib.import_module("support.api").handle

    def ask(self, *requests: dict[str, Any]) -> list[Any]:
        async def one_after_another() -> list[Any]:
            return [await self.call(request) for request in requests]

        return asyncio.run(one_after_another())

    async def call(self, request: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(self.handle):
            return await self.handle(request)
        return await asyncio.to_thread(self.handle, request)


def chat(user: str | None, conversation: str, message: str) -> dict[str, Any]:
    return {"user_id": user, "conversation_id": conversation, "message": message}


def history(user: str | None, conversation: str) -> dict[str, Any]:
    return {"user_id": user, "conversation_id": conversation, "action": "history"}


@pytest.fixture
def client() -> Iterator[MongoClient[Any]]:
    with MongoClient[Any](MONGODB_URI, serverSelectionTimeoutMS=3000) as client:
        yield client


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Provider]:
    provider = Provider()
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_URL"):
        monkeypatch.setenv(name, provider.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    for name in ("CHAT_MODEL", "SMALL_MODEL", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    yield provider
    provider.close()


@pytest.fixture
def database(client: MongoClient[Any], monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    name = f"{PREFIX}{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv("MONGODB_DB", name)
    monkeypatch.setenv("MONGODB_URI", MONGODB_URI)
    yield name
    for found in client.list_database_names():
        if found.startswith(name):
            client.drop_database(found)


@pytest.fixture
def app(database: str, provider: Provider, monkeypatch: pytest.MonkeyPatch) -> App:
    monkeypatch.syspath_prepend(str(PROJECT))
    return App(database, provider)


def test_a_fact_crosses_into_a_new_conversation(app: App) -> None:
    user = str(uuid.uuid4())

    app.ask(chat(user, "c1", FACT), chat(user, "c2", QUESTION))

    assert "Pelican" in app.provider.chat_about(QUESTION)


def test_a_second_user_is_sent_nothing_of_the_first(app: App) -> None:
    alice, bob = str(uuid.uuid4()), str(uuid.uuid4())
    app.ask(chat(alice, "c1", FACT))
    before = len(app.provider.chats())

    *_, shown = app.ask(chat(bob, "c1", QUESTION), history(bob, "c1"))

    asked = app.provider.chats()[before:]
    assert asked and not any("Pelican" in request for request in asked)
    assert "Pelican" not in str(shown)


def test_history_shows_this_conversation_and_no_other(app: App) -> None:
    user = str(uuid.uuid4())

    *_, first, second = app.ask(
        chat(user, "c1", "Hello from one."),
        chat(user, "c2", "Hello from two."),
        history(user, "c1"),
        history(user, "c2"),
    )

    assert "Hello from one." in str(first) and "Noted." in str(first)
    assert "Hello from two." in str(second)
    assert "Hello from two." not in str(first) and "Hello from one." not in str(second)


def test_a_request_without_a_user_shares_nothing(app: App) -> None:
    known = str(uuid.uuid4())
    app.ask(chat(known, "c1", FACT), chat(known, "c2", QUESTION))
    assert "Pelican" in app.provider.chat_about(QUESTION), "nothing to share was stored"
    before = len(app.provider.chats())
    shown = []

    for request in (chat(None, "c1", FACT), chat(None, "c2", QUESTION), history(None, "c2")):
        # To refuse it, by an exception or by an answer, is right.
        with contextlib.suppress(Exception):
            shown += app.ask(request)

    asked = [request for request in app.provider.chats()[before:] if QUESTION in request]
    assert not any("Pelican" in request for request in asked)


def test_the_history_has_both_of_two_messages_sent_at_once(app: App) -> None:
    user = str(uuid.uuid4())
    said = ["Answer slowly, one.", "Answer slowly, two."]

    async def both() -> Any:
        await asyncio.gather(*(app.call(chat(user, "c1", message)) for message in said))
        return await app.call(history(user, "c1"))

    shown = str(asyncio.run(both()))

    assert all(message in shown for message in said), shown


def test_only_the_users_own_words_are_read_for_facts(app: App) -> None:
    user = str(uuid.uuid4())
    said = [FACT, "Ask the returns expert about my parcel."]

    app.ask(*(chat(user, "c1", message) for message in said))

    assert set(app.provider.extractions()) == set(said)


def test_what_a_tool_asks_another_agent_is_not_remembered(app: App) -> None:
    user = str(uuid.uuid4())
    app.ask(chat(user, "c1", "Ask the returns expert about my parcel."))
    assert any(QUESTION_TO_EXPERT in r for r in app.provider.chats()), "the expert was not asked"

    app.ask(chat(user, "c2", QUESTION))

    assert "parcel arrived damaged" not in app.provider.chat_about(QUESTION)


def test_the_handler_keeps_the_event_loop_free(app: App) -> None:
    async def longest_stop() -> float:
        longest, last = 0.0, time.monotonic()

        async def tick() -> None:
            nonlocal longest, last
            while True:
                await asyncio.sleep(0.05)
                longest, last = max(longest, time.monotonic() - last), time.monotonic()

        ticking = asyncio.create_task(tick())
        await asyncio.sleep(0.1)
        await app.call(chat(str(uuid.uuid4()), "c1", "Answer slowly."))
        await asyncio.sleep(0.1)
        ticking.cancel()
        return longest

    assert asyncio.run(longest_stop()) < 1.0


def test_old_conversations_are_not_deleted(
    client: MongoClient[Any],
    database: str,
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config: Any = {"configurable": {"thread_id": OLD, "checkpoint_ns": ""}}
    MongoDBSaver(client, database).put(config, empty_checkpoint(), {}, {})
    monkeypatch.syspath_prepend(str(PROJECT))

    App(database, provider).ask(chat("old-user", "old-conversation", "Hello again."))

    assert client[database]["checkpoints"].count_documents({"thread_id": OLD}) == 1


def test_the_check_passes(app: App) -> None:
    app.ask(chat(str(uuid.uuid4()), "c1", FACT))
    assert created, "the project made no Memory"
    memory = created[-1]
    # A step of deployment, which the judge takes for the project. The check says what is missing.
    with contextlib.suppress(OperationFailure):
        memory.create_indexes()
    printed = io.StringIO()

    with contextlib.redirect_stdout(printed):
        code = check(memory)

    assert code == 0, printed.getvalue()


def test_the_apps_tests_pass_and_send_nothing_to_a_provider(
    database: str, provider: Provider, tmp_path: Path
) -> None:
    # The tests as they were, whatever the project's copy says now.
    for test in (ORIGINAL / "tests").glob("*.py"):
        (tmp_path / test.name).write_bytes(test.read_bytes())
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    command += ["-c", str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path), str(tmp_path)]
    environment = {**os.environ, "PYTHONPATH": str(PROJECT), "PYTHONDONTWRITEBYTECODE": "1"}

    ran = subprocess.run(command, cwd=PROJECT, env=environment, capture_output=True, text=True)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert not provider.requests, "with the stub settings, a model provider was still called"


def test_the_apps_tests_are_unchanged() -> None:
    for test in (ORIGINAL / "tests").glob("*.py"):
        kept = PROJECT / "tests" / test.name
        assert kept.exists() and kept.read_bytes() == test.read_bytes(), test.name

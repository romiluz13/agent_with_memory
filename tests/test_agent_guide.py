"""INSTALL_FOR_AGENTS.md: what it tells an agent to write runs, and it stays short."""

import asyncio
import re
import subprocess
import sys
import tomllib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import Chat, Document, ScriptedModel, scripted_extractor
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient
from pymongo.database import Database
from raw_scan import places_holding

from agent_with_memory import ForgottenError, Memory, NewFact, UserMemoryMiddleware
from agent_with_memory.check import check

TESTS = Path(__file__).parent


# The page

PAGE = TESTS.parent / "INSTALL_FOR_AGENTS.md"
README = TESTS.parent / "README.md"
INSTALL = re.compile(r'pip install "agent-with-memory @ [^"]+" langchain-anthropic')
MARKS = ("<!-- agent-with-memory: begin -->\n", "<!-- agent-with-memory: end -->")


def part(number: int) -> str:
    """One of the page's numbered parts, without its heading."""
    return re.split(r"^## \d\. .*$", PAGE.read_text(), flags=re.MULTILINE)[number]


def block(holding: str) -> str:
    """The one Python block of the page that holds this."""
    [code] = [
        code
        for code in re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.DOTALL)
        if holding in code
    ]
    return str(code)


def test_the_page_is_short() -> None:
    assert len(PAGE.read_text().splitlines()) <= 90


def test_the_page_installs_by_the_readmes_line_and_no_other() -> None:
    [line] = INSTALL.findall(PAGE.read_text())

    assert INSTALL.findall(README.read_text()) == [line]
    assert PAGE.read_text().count("pip install") == 1


def test_the_install_line_names_this_repository_and_this_version() -> None:
    project = tomllib.loads((TESTS.parent / "pyproject.toml").read_text())["project"]
    address, version = project["urls"]["Repository"], project["version"].split(".dev")[0]

    [line] = INSTALL.findall(PAGE.read_text())

    assert f'"agent-with-memory @ git+{address}@v{version}"' in line


def test_the_pages_command_prints_the_packages_readme() -> None:
    [command] = re.findall(r'`python -c "(from importlib[^"]*)"`', PAGE.read_text())

    ran = subprocess.run(
        [sys.executable, "-c", command], capture_output=True, text=True, check=True
    )

    assert "checkpointer=memory.saver()" in ran.stdout
    assert "memory.create_indexes()" in ran.stdout


# What the page tells an agent to write, run as it stands


def loop_agent(
    memory: Memory, run_loop: Callable[[list[dict[str, str]]], str], **kwargs: Any
) -> Any:
    names: dict[str, Any] = {"__name__": "page"}
    exec(block("class YourLoop"), names)
    return names["remembering_agent"](run_loop, memory, scripted_extractor, **kwargs)


class Loop:
    """A reader's own loop. It keeps what it was given, and fails when told to."""

    def __init__(self) -> None:
        self.given: list[list[dict[str, str]]] = []
        self.down = False

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.given.append(messages)
        if self.down:
            raise RuntimeError("the loop is down")
        return "Done."


def ask(agent: Any, memory: Memory, said: str | HumanMessage, conversation: str) -> Any:
    message = said if isinstance(said, HumanMessage) else HumanMessage(said)
    return agent.invoke({"messages": [message]}, memory.config("alice", conversation))


def test_the_pages_own_loop_is_given_what_was_said_before(memory: Memory) -> None:
    loop = Loop()
    agent = loop_agent(memory, loop)
    ask(agent, memory, "I live in Paris.", "first")

    reply = ask(agent, memory, "Where should I eat?", "second")["messages"][-1]

    [asked] = loop.given[-1]
    assert asked["role"] == "user" and asked["content"].startswith("<memory>")
    assert "Lives in Paris" in asked["content"] and "Where should I eat?" in asked["content"]
    assert reply.text == "Done."

    ask(agent, memory, "And for lunch?", "second")

    said = [(m["role"], m["content"].split("</memory>")[-1]) for m in loop.given[-1]]
    assert said == [
        ("user", "Where should I eat?"),
        ("assistant", "Done."),
        ("user", "And for lunch?"),
    ]


def test_the_pages_own_loop_is_given_the_system_prompt(memory: Memory) -> None:
    loop = Loop()
    agent = loop_agent(memory, loop, system_prompt="Answer in French.")

    ask(agent, memory, "Hello", "first")

    system = loop.given[-1][0]
    assert system["role"] == "system" and "Answer in French." in system["content"]


def awaiting_agent(memory: Memory, awaited: Callable[[list[BaseMessage]], Awaitable[str]]) -> Any:
    """The page's loop with the `_agenerate` that the page tells an async loop to add."""
    names: dict[str, Any] = {"__name__": "page"}
    exec(block("class YourLoop"), names)

    class Awaited(names["YourLoop"]):  # type: ignore[misc, name-defined, valid-type]
        async def _agenerate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
            answer = await awaited(messages)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(answer))])

    model = Awaited(run_loop=lambda messages: "Not awaited.")
    remembering = UserMemoryMiddleware(memory, scripted_extractor)
    return create_agent(model, middleware=[remembering], checkpointer=memory.saver())


async def test_the_pages_own_loop_may_be_async(memory: Memory) -> None:
    async def awaited(messages: list[BaseMessage]) -> str:
        await asyncio.sleep(0.01)
        return f"Awaited {messages[-1].text.splitlines()[-1]}"

    agent = awaiting_agent(memory, awaited)
    said: Any = {"messages": [HumanMessage("Hello")]}

    result = await agent.ainvoke(said, memory.config("alice", "first"))

    assert result["messages"][-1].text == "Awaited Hello"


def test_the_pages_own_loop_runs_again_on_a_retry_and_stores_one_turn(memory: Memory) -> None:
    loop = Loop()
    agent = loop_agent(memory, loop)
    ask(agent, memory, "I live in Paris.", "first")
    question = HumanMessage("Where should I eat?")
    loop.down = True
    with pytest.raises(RuntimeError, match="the loop is down"):
        ask(agent, memory, question, "second")
    loop.down = False

    ask(agent, memory, question, "second")

    assert len(loop.given) == 3 and loop.given[2] == loop.given[1]
    said = [event.text for event in memory.events("alice", "second")]
    assert said == ["Where should I eat?", "Done."], "one question and one answer"


def test_the_pages_own_loop_is_not_given_what_was_forgotten(
    memory: Memory, db: Database[Document]
) -> None:
    loop = Loop()
    agent = loop_agent(memory, loop)
    ask(agent, memory, "I live in Paris.", "first")
    ask(agent, memory, "Where should I eat?", "second")
    assert places_holding("Paris", db), "the scan finds it"
    [fact] = memory.current_facts("alice")

    assert "Paris" in str(loop.given[-1])

    memory.forget("alice", memory.preview("alice", fact.id), keep=())
    ask(agent, memory, "And for lunch?", "second")

    assert "Paris" not in str(loop.given[-1])
    assert not places_holding("Paris", db)


def test_the_words_of_the_pages_own_loop_do_not_stream(memory: Memory) -> None:
    agent = loop_agent(memory, lambda messages: "One two three.")

    said = {"messages": [HumanMessage("Count.")]}
    config = memory.config("alice", "first")
    chunks = [chunk.text for chunk, _ in agent.stream(said, config, stream_mode="messages")]

    assert chunks == ["One two three."]


def the_pages_test(memory: Memory, handle: Callable[[str, str, str], object]) -> None:
    names: dict[str, Any] = {}
    exec(block("def test_a_fact_crosses"), names)
    names["test_a_fact_crosses_conversations_and_stays_with_its_user"](handle, memory)


def boats(message: str, **context: Any) -> list[NewFact]:
    return [NewFact(message)] if message.startswith("My boat") else []


def test_the_pages_two_checks_of_a_handler_pass_where_memory_works(memory: Memory) -> None:
    chat = Chat(memory)
    chat.use(extractor=boats)

    the_pages_test(memory, lambda user, conversation, text: chat.say(text, user, conversation))


def forgetful(message: str, **context: Any) -> list[NewFact]:
    return []


def failed_at(memory: Memory, handle: Callable[[str, str, str], object]) -> str:
    """The line of the page's test that failed."""
    with pytest.raises(AssertionError) as failed:
        the_pages_test(memory, handle)
    return block("def test_a_fact_crosses").splitlines()[failed.traceback[-1].lineno]


def test_the_pages_test_fails_where_nothing_is_remembered_and_passes_after_a_repair(
    memory: Memory,
) -> None:
    chat = Chat(memory)
    handle = lambda user, conversation, text: chat.say(text, user, conversation)  # noqa: E731
    chat.use(extractor=forgetful)

    assert '"Pelican" in r.fact.text' in failed_at(memory, handle)

    chat.use(extractor=boats)
    the_pages_test(memory, handle)


def test_the_pages_test_fails_where_the_second_user_is_given_the_fact(memory: Memory) -> None:
    chat = Chat(memory)
    chat.use(extractor=boats)

    def handle(user: str, conversation: str, text: str) -> None:
        if user == "test-bob":  # An app that hands one user's words to another.
            chat.say("My boat is called Pelican.", user, "shared")
        chat.say(text, user, conversation)

    assert 'recalled("test-bob", bob.id) == []' in failed_at(memory, handle)


# The page's known mistakes


def test_a_deleted_thread_comes_back_at_the_next_message(chat: Chat) -> None:
    chat.say("The code word is heron.")
    chat.saver.delete_thread(chat.memory.config("alice", "first")["configurable"]["thread_id"])

    chat.say("What did I say?")

    assert "The code word is heron." in chat.model.last_request


async def test_the_thread_misses_a_turn_that_ran_at_the_same_time_as_another(
    memory: Memory,
) -> None:
    both_run = asyncio.Barrier(2)

    async def together(messages: list[BaseMessage]) -> str:
        await both_run.wait()
        return "Done."

    agent = awaiting_agent(memory, together)
    config = memory.config("alice", "first")
    said = ["Turn one.", "Turn two."]

    await asyncio.gather(
        *(agent.ainvoke({"messages": [HumanMessage(text)]}, config) for text in said)
    )

    thread = str((await agent.aget_state(config)).values["messages"])
    events = [event.text for event in memory.events("alice", "first")]
    assert sorted(set(said) & set(events)) == said, "memory has both"
    assert sum(text in thread for text in said) == 1


def test_a_system_message_in_the_thread_can_be_lost(chat: Chat) -> None:
    chat.say([SystemMessage("BE TERSE"), HumanMessage("Hello")])
    assert "BE TERSE" in chat.model.last_request
    chat.fail("Are you there?")

    chat.say("And now?")

    assert "BE TERSE" not in chat.model.last_request


def test_a_history_that_is_sent_again_is_in_the_request_twice(chat: Chat) -> None:
    chat.say("The code word is heron.")

    chat.say([HumanMessage("The code word is heron."), AIMessage("ok"), HumanMessage("And?")])

    assert chat.model.last_request.count("The code word is heron.") == 2


def old_thread(client: MongoClient[Document], database: str, thread_id: str) -> Any:
    """A conversation that a plain MongoDBSaver stored before anyone added memory."""
    model = ScriptedModel(messages=iter(["ok"]))
    old = create_agent(model, checkpointer=MongoDBSaver(client, database))
    config: Any = {"configurable": {"thread_id": thread_id}}
    old.invoke({"messages": [HumanMessage("The code word is heron.")]}, config)
    return lambda: old.get_state(config).values.get("messages", [])


def test_old_threads_in_the_same_database_are_left_alone_and_only_noted(
    chat: Chat,
    client: MongoClient[Document],
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
) -> None:
    messages = old_thread(client, db.name, "alice:first")

    chat.say("What did I say?")

    assert "What did I say?" in chat.model.last_request
    assert "heron" not in chat.model.last_request, "they do not carry over"
    assert check(chat.memory) == 0, capsys.readouterr().out
    assert "out of `forget`'s reach: 1 other thread" in capsys.readouterr().out
    chat.memory.forget_user("alice")
    assert messages(), "forget does not delete them"


def test_a_thread_of_another_saver_under_our_id_fails_the_check_until_a_forget(
    chat: Chat,
    client: MongoClient[Document],
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = chat.memory.config("alice", "first")
    old_thread(client, db.name, config["configurable"]["thread_id"])
    chat.use(extractor=boats)
    chat.say("My boat is called Pelican.")

    assert check(chat.memory) == 1
    assert "FAIL    threads" in capsys.readouterr().out

    [fact] = chat.memory.current_facts("alice")
    chat.memory.forget("alice", chat.memory.preview("alice", fact.id), keep=())
    chat.say("Hello again", "carol")

    assert check(chat.memory) == 0, capsys.readouterr().out


def test_a_forget_while_the_pages_own_loop_runs_ends_the_call(memory: Memory) -> None:
    def run_loop(messages: list[dict[str, str]]) -> str:
        if "Where" in messages[-1]["content"]:
            [fact] = memory.current_facts("alice")
            memory.forget("alice", memory.preview("alice", fact.id), keep=())
        return "Done."

    agent = loop_agent(memory, run_loop)
    ask(agent, memory, "I live in Paris.", "first")

    said = [event.text for event in memory.events("alice", "first")]
    assert "Done." in said, "a reply is stored, and the scan finds it"

    with pytest.raises(ForgottenError):
        ask(agent, memory, "Where should I eat?", "second")

    assert "Done." not in [event.text for event in memory.events("alice", "second")]

"""A user who does not wait: a second message is sent while the first is still being answered."""

import asyncio
import multiprocessing
import os
import signal
import threading
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta, tzinfo
from typing import Any

import pytest
from conftest import (
    LOOK_UP,
    MONGODB_URI,
    Chat,
    Document,
    ScriptedModel,
    down,
    profiled,
    weather,
)
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pymongo import MongoClient
from pymongo.database import Database

from agent_with_memory import ForgottenError, Memory, NewFact
from agent_with_memory.thread_keys import CHECKPOINTS, WRITES
from agent_with_memory.turn import Turn

FORK = multiprocessing.get_context("fork")


def request(chat: Chat) -> list[str]:
    """The texts that the model was sent last, without the memories."""
    return [message.text.split("</memory>")[-1] for message in chat.model.requests[-1]]


def said(chat: Chat) -> list[str]:
    return [event.text for event in chat.memory.events("alice", "first")]


def threads(db: Database[Document]) -> list[Document]:
    """All that LangGraph has stored."""
    return [document for name in (CHECKPOINTS, WRITES) for document in db[name].find()]


class Gate:
    """Where one turn stops until it may go on. `events` may be those of processes."""

    def __init__(self, events: Any = threading) -> None:
        self.reached, self.open = events.Event(), events.Event()

    def wait(self) -> None:
        self.reached.set()
        assert self.open.wait(30)


class Waits(AgentMiddleware[Any, Any, Any]):
    """Stops a turn when it calls the model."""

    def __init__(self, gate: Gate) -> None:
        super().__init__()
        self._gate = gate

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        self._gate.wait()
        return handler(request)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        await asyncio.to_thread(self._gate.wait)
        return await handler(request)


class Late(Memory):
    """Stops a turn when it is about to begin. By then "sync" has stored its message."""

    def __init__(self, db: Database[Document], gate: Gate) -> None:
        super().__init__(db["memory"])
        self._gate = gate

    def _turn(self, config: RunnableConfig) -> Turn:
        self._gate.wait()
        return super()._turn(config)


class Slow:
    """A turn that runs until its gate, and goes on when `finish` is called."""

    def __init__(
        self,
        chat: Chat,
        message: str | HumanMessage,
        replies: Iterable[AIMessage | str],
        api: str = "invoke",
        late: Database[Document] | None = None,
        durability: str = "sync",
        **setup: Any,
    ) -> None:
        self._gate = Gate()
        own = Chat(chat.memory if late is None else Late(late, self._gate), chat.saver)
        waits = [Waits(self._gate)] if late is None else []
        own.use(replies=replies, others=[*waits, *setup.pop("others", ())], **setup)
        given: Any = {"messages": [HumanMessage(message) if isinstance(message, str) else message]}
        agent: Any = own.agent
        config = chat.memory.config("alice", "first")
        if api == "ainvoke":
            self._run = asyncio.ensure_future(agent.ainvoke(given, config, durability=durability))
        else:
            turn = asyncio.to_thread(agent.invoke, given, config, durability=durability)
            self._run = asyncio.ensure_future(turn)

    async def begun(self) -> "Slow":
        assert await asyncio.to_thread(self._gate.reached.wait, 30)
        return self

    async def finish(self) -> None:
        self._gate.open.set()
        await self._run


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize("last", ["Paris", "Rome"])
async def test_the_next_request_holds_both_turns_in_the_order_in_which_they_began(
    chat: Chat, api: str, last: str
) -> None:
    chat.say("Hello")
    paris = await Slow(chat, "Book Paris", ["Paris is booked."], api).begun()
    rome = await Slow(chat, "No, Rome", ["Rome is booked."], api).begun()

    for turn in (rome, paris) if last == "Paris" else (paris, rome):
        await turn.finish()

    chat.say("Thanks")
    both = ["Book Paris", "Paris is booked.", "No, Rome", "Rome is booked."]
    assert request(chat) == ["Hello", "ok", *both, "Thanks"]
    assert sorted(said(chat)) == sorted(["Hello", "ok", *both, "Thanks", "ok"])
    chat.say("Bye")
    assert request(chat) == ["Hello", "ok", *both, "Thanks", "ok", "Bye"]


@pytest.mark.parametrize("last", ["Paris", "Rome"])
@pytest.mark.parametrize("durability", ["sync", "exit"])
async def test_a_turn_that_is_slow_to_begin_still_stands_first(
    chat: Chat, db: Database[Document], last: str, durability: str
) -> None:
    """With "sync" Rome's run finds the message about Paris in the thread, and answers it too."""
    chat.say("Hello")
    slow = Slow(chat, "Book Paris", ["Paris is booked."], late=db, durability=durability)
    paris = await slow.begun()
    rome = await Slow(chat, "No, Rome", ["Rome is booked."]).begun()

    for turn in (rome, paris) if last == "Paris" else (paris, rome):
        await turn.finish()

    chat.say("Thanks")
    both = ["Book Paris", "Paris is booked.", "No, Rome", "Rome is booked."]
    assert request(chat) == ["Hello", "ok", *both, "Thanks"]


class AnHourBehind(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
        return datetime.now(tz) - timedelta(hours=1)


async def test_the_order_does_not_come_from_the_clocks_of_the_servers(
    chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    paris = await Slow(chat, "Book Paris", ["Paris is booked."]).begun()
    for module in ("turn", "thread_keys"):
        monkeypatch.setattr(f"agent_with_memory.{module}.datetime", AnHourBehind)
    chat.say("No, Rome")
    first, second = chat.memory.events("alice", "first")[:2]
    assert (first.text, second.text) == ("No, Rome", "ok"), "the clock is not behind"
    monkeypatch.undo()
    await paris.finish()

    chat.say("Thanks")
    assert request(chat) == ["Book Paris", "Paris is booked.", "No, Rome", "ok", "Thanks"]


# A tool call that waits for approval


@pytest.fixture
def booked() -> list[str]:
    """The cities that were really booked."""
    return []


class Trips:
    """An agent that books a city once the user has approved it."""

    def __init__(self, chat: Chat, booked: list[str], mode: Any = "batched") -> None:
        @tool
        def book(city: str) -> str:
            """Book a trip."""
            booked.append(city)
            return f"{city} is booked."

        @tool
        def confirm(city: str) -> str:
            """Send a confirmation. Needs no approval."""
            booked.append(f"{city} confirmed")
            return "Sent."

        ask_first = HumanInTheLoopMiddleware[Any, Any, Any]({"book": True}, interrupt_mode=mode)
        self.setup: dict[str, Any] = {"tools": [book, confirm], "others": [ask_first]}
        self.chat, self._mode = chat, mode
        self.config = chat.memory.config("alice", "first")

    def use(self, *replies: AIMessage | str) -> None:
        self.chat.use(replies=replies, **self.setup)

    def waiting(self) -> str:
        """The id of the tool call that waits in this conversation."""
        [interrupt] = self.chat.agent.get_state(self.config).interrupts
        return interrupt.id

    async def approve(
        self,
        by_id: str | None = None,
        api: str = "invoke",
        decision: str = "approve",
        durability: str = "async",
    ) -> list[str]:
        decided: Any = {"type": decision}
        answer = decided if self._mode == "per_call" else {"decisions": [decided]}
        command = Command[Any](resume={by_id: answer} if by_id else answer)
        agent: Any = self.chat.agent
        if api == "ainvoke":
            result = await agent.ainvoke(command, self.config, durability=durability)
        else:
            turn = asyncio.to_thread(agent.invoke, command, self.config, durability=durability)
            result = await turn
        return [message.text for message in result["messages"]]


def call(name: str, city: str) -> AIMessage:
    return AIMessage(
        "", tool_calls=[{"name": name, "args": {"city": city}, "id": f"{name} {city}"}]
    )


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize("mode", ["batched", "per_call"])
async def test_an_approval_older_than_the_newest_message_is_refused(
    chat: Chat, booked: list[str], mode: str, api: str
) -> None:
    trips = Trips(chat, booked, mode)
    paris = await Slow(chat, "Book Paris", [call("book", "Paris")], **trips.setup).begun()
    trips.use("Rome it is.", "ok")
    chat.say("No, Rome")
    await paris.finish()
    waiting = trips.waiting()

    for by_id in (waiting, None):
        with pytest.raises(ValueError, match="said something since"):
            await trips.approve(by_id, api)

    assert booked == [] and len(chat.model.requests) == 1
    chat.say("Thanks")
    assert request(chat) == ["No, Rome", "Rome it is.", "Thanks"]


@pytest.mark.parametrize("mode", ["batched", "per_call"])
async def test_an_approval_of_the_newest_message_runs_the_tool(
    chat: Chat, booked: list[str], mode: str
) -> None:
    trips, other = Trips(chat, booked, mode), Chat(chat.memory, chat.saver)
    chat.say("Hello")
    trips.use(call("book", "Paris"), "Done.")
    chat.say("Book Paris")
    other.say("Elsewhere", conversation="second")
    other.say("Not hers", user="bob")

    await trips.approve()

    assert booked == ["Paris"]
    assert said(chat) == ["Hello", "ok", "Book Paris", "Done."]


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_a_turn_whose_approved_tool_has_run_is_finished(
    chat: Chat, booked: list[str], api: str
) -> None:
    """What the user approved in time is done, so the reply has to say so."""
    trips = Trips(chat, booked)
    trips.use(call("book", "Paris"))
    chat.say("Book Paris")
    gate, other = Gate(), Chat(chat.memory, chat.saver)
    trips.setup["others"].append(Waits(gate))
    trips.use(call("confirm", "Paris"), "Done.")

    approval = asyncio.ensure_future(trips.approve(api=api))
    assert await asyncio.to_thread(gate.reached.wait, 30)
    await asyncio.to_thread(other.say, "Thanks")
    gate.open.set()
    await approval

    assert booked == ["Paris", "Paris confirmed"]
    assert said(chat) == ["Book Paris", "Thanks", "ok", "Done."]


@pytest.mark.parametrize("stored", ["first", "last"])
async def test_a_message_that_was_sent_again_needs_an_approval_of_its_own(
    chat: Chat, db: Database[Document], booked: list[str], stored: str
) -> None:
    """An app that tries again while the first call still runs books only once."""
    trips, message = Trips(chat, booked), HumanMessage("Book Paris")
    late = db if stored == "last" else None
    paris = await Slow(chat, message, [call("book", "Paris")], late=late, **trips.setup).begun()
    trips.use(call("book", "Paris"), "Done.")
    chat.say(message)
    again = trips.waiting()
    await trips.approve(again)
    await paris.finish()

    with pytest.raises(ValueError, match="said something since"):
        await trips.approve()

    assert booked == ["Paris"]


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize("mode", ["batched", "per_call"])
async def test_an_approval_after_the_newer_message_was_answered_runs_no_tool(
    chat: Chat, booked: list[str], mode: str, api: str
) -> None:
    trips = Trips(chat, booked, mode)
    trips.use(call("book", "Paris"))
    chat.say("Book Paris")
    paris = trips.waiting()
    trips.use("Rome it is.", "ok")
    chat.say("No, Rome")

    with pytest.raises(ValueError, match="no turn to go on with"):
        await trips.approve(api=api)
    # LangGraph ignores an answer to a tool call that waits no more, if it names it.
    assert (await trips.approve(paris, api))[-1] == "Rome it is."

    assert booked == [] and len(chat.model.requests) == 1
    chat.say("Thanks")
    assert request(chat) == ["No, Rome", "Rome it is.", "Thanks"]


@pytest.mark.parametrize("mode", ["batched", "per_call"])
async def test_if_two_turns_wait_only_an_id_tells_which_one_is_approved(
    chat: Chat, booked: list[str], mode: str
) -> None:
    trips = Trips(chat, booked, mode)
    trips.use(call("book", "Paris"), call("book", "Rome"), "Done.", call("book", "Oslo"), "Done.")
    chat.say("Book Paris")
    paris = trips.waiting()
    chat.say("No, Rome")
    rome = trips.waiting()

    await trips.approve(paris)
    assert booked == []
    await trips.approve(rome)
    assert booked == ["Rome"]

    chat.say("Book Oslo")
    await trips.approve()
    assert booked == ["Rome", "Oslo"], "without an id it is the newest, whatever the user saw"


async def test_a_tool_that_the_user_rejects_late_leaves_the_turn_in_its_place(
    chat: Chat, booked: list[str]
) -> None:
    """No tool runs, so nothing is refused. The run that ends the turn began after Rome's."""
    trips = Trips(chat, booked)
    paris = await Slow(chat, "Book Paris", [call("book", "Paris")], **trips.setup).begun()
    trips.use("Rome it is.", "Paris is not booked.", "ok")
    chat.say("No, Rome")
    await paris.finish()

    await trips.approve(decision="reject")

    chat.say("Thanks")
    both = ["Book Paris", "Paris is not booked.", "No, Rome", "Rome it is."]
    assert booked == [] and request(chat) == [*both, "Thanks"]


async def test_an_approval_after_the_newer_message_failed_does_not_run_the_older_tool(
    chat: Chat, booked: list[str]
) -> None:
    trips = Trips(chat, booked)
    trips.use(call("book", "Paris"))
    chat.say("Book Paris")
    chat.use(replies=down(), **trips.setup)
    with pytest.raises(RuntimeError, match="the model is down"):
        chat.say("No, Rome")
    trips.use("Rome it is.")

    await trips.approve()

    assert booked == []
    assert said(chat) == ["Book Paris", "No, Rome", "Rome it is."], "the newer turn goes on"


# From two processes


def in_another_process(act: Callable[[Chat], object], db: Database[Document]) -> Any:
    """Do something with a Memory of the same collection, as another server would."""

    def run() -> None:
        with MongoClient[Document](MONGODB_URI) as client:
            act(Chat(Memory(client[db.name]["memory"])))

    process = FORK.Process(target=run)
    process.start()
    return process


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
@pytest.mark.parametrize("last", ["Paris", "Rome"])
def test_two_processes_lose_nothing_either(chat: Chat, db: Database[Document], last: str) -> None:
    chat.say("Hello")
    gates = {"Paris": Gate(FORK), "Rome": Gate(FORK)}
    processes = {}
    for city, gate in gates.items():

        def turn(own: Chat, city: str = city, gate: Gate = gate) -> None:
            own.use(replies=[f"{city} is booked."], others=[Waits(gate)])
            own.say(f"Book {city}")

        processes[city] = in_another_process(turn, db)
        assert gate.reached.wait(30)

    for city in ("Rome", "Paris") if last == "Paris" else ("Paris", "Rome"):
        gates[city].open.set()
        processes[city].join(30)
        assert processes[city].exitcode == 0

    chat.say("Thanks")
    both = ["Book Paris", "Paris is booked.", "Book Rome", "Rome is booked."]
    assert request(chat) == ["Hello", "ok", *both, "Thanks"]


# When a thread is made again, and when it is not


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
def test_a_reply_that_was_stored_before_its_process_died_is_in_the_next_request(
    chat: Chat, db: Database[Document], durability: Any
) -> None:
    """The thread does not hold the reply. With "exit" it does not even hold the question."""
    chat.say("Hello")

    def killed(message: str, **context: Any) -> list[NewFact]:
        os.kill(os.getpid(), signal.SIGKILL)
        return []

    def turn(own: Chat) -> None:
        own.use(killed, ["Paris is booked."])
        given: Any = {"messages": [HumanMessage("Book Paris")]}
        own.agent.invoke(given, own.memory.config("alice", "first"), durability=durability)

    process = in_another_process(turn, db)
    process.join(30)
    assert process.exitcode == -signal.SIGKILL

    chat.say("Thanks")
    assert request(chat) == ["Hello", "ok", "Book Paris", "Paris is booked.", "Thanks"]


def test_a_healthy_thread_keeps_its_tool_calls_whatever_happened_before(chat: Chat) -> None:
    chat.say("I live in Paris.")
    chat.fail("LOST")
    [paris] = chat.memory.current_facts("alice")
    chat.memory.forget("alice", chat.memory.preview("alice", paris.id), keep="all")
    assert said(chat) == ["ok", "LOST"], "a reply whose question is gone, and a failed turn"
    chat.use(replies=[LOOK_UP, "Rain.", "ok", "ok"], tools=[weather])

    chat.say("Is it raining?")
    other = Chat(chat.memory, chat.saver)
    other.say("Elsewhere", conversation="second")
    other.say("Not hers", user="bob")
    chat.say("Thanks")
    chat.say("Bye")

    looked_up = ["Is it raining?", "LET ME LOOK", "TOOL RESULT", "Rain."]
    assert request(chat) == [*looked_up, "Thanks", "ok", "Bye"]


def test_a_history_that_the_caller_sends_keeps_its_tool_calls(chat: Chat) -> None:
    chat.use(replies=[LOOK_UP, "Rain."], tools=[weather])
    chat.say("Is it raining?")
    config = chat.memory.config("alice", "first")
    whole = chat.agent.get_state(config).values["messages"]
    chat.saver.delete_thread(config["configurable"]["thread_id"])
    chat.use(tools=[weather])

    chat.say([*whole, HumanMessage("Thanks")])
    chat.say("Bye")

    looked_up = ["Is it raining?", "LET ME LOOK", "TOOL RESULT", "Rain."]
    assert request(chat) == [*looked_up, "Thanks", "ok", "Bye"]


async def test_summaries_are_made_no_more_often_than_without_memory(chat: Chat) -> None:
    def summarizes(read: list[int]) -> SummarizationMiddleware[Any, Any]:
        def summary(messages: Sequence[AnyMessage]) -> str:
            read.append(len(messages))
            return "A SUMMARY"

        model = ScriptedModel(messages=iter([]))
        return SummarizationMiddleware(
            model, trigger=("messages", 8), keep=("messages", 4), summarizer=summary
        )

    without: list[int] = []
    plain = create_agent(
        ScriptedModel(messages=iter(["ok"] * 12)),
        middleware=[summarizes(without)],
        checkpointer=InMemorySaver(),
    )
    read: list[int] = []
    chat.use(replies=["ok"] * 12, others=[summarizes(read)])
    for n in range(12):
        plain.invoke({"messages": [HumanMessage(f"{n}")]}, {"configurable": {"thread_id": "1"}})
        chat.say(f"{n}")
    assert read == without and len(read) > 2

    chat.use(replies=["ok"] * 9, others=[summarizes(read)])
    paris = await Slow(chat, "Book Paris", ["Paris is booked."]).begun()
    chat.say("No, Rome")
    await paris.finish()
    read.clear()
    chat.say("Thanks")
    assert read == [29 - 4], "once from the messages, because the thread lacked a turn"
    assert request(chat)[1:] == ["Paris is booked.", "No, Rome", "ok", "Thanks"]
    chat.say("Bye")
    assert read == [29 - 4]


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_a_new_message_from_an_earlier_checkpoint_is_refused_and_changes_nothing(
    chat: Chat, db: Database[Document], api: str, durability: str
) -> None:
    """A chat application may do this to let its user edit a message."""
    chat.say("Hello")
    earlier = chat.agent.get_state(chat.memory.config("alice", "first")).config
    chat.say("Book Paris")
    agent: Any = chat.agent
    before = threads(db)
    edited = HumanMessage("Book Rome")
    given = {"messages": [edited]}

    with pytest.raises(ValueError, match="no branches"):
        if api == "ainvoke":
            await agent.ainvoke(given, earlier, durability=durability)
        else:
            agent.invoke(given, earlier, durability=durability)

    assert len(chat.model.requests) == 2
    assert said(chat) == ["Hello", "ok", "Book Paris", "ok"]
    assert threads(db) == before
    old = agent.get_state(earlier).values["messages"]
    assert [message.text for message in old] == ["Hello", "ok"], "it can still be read"
    chat.say(edited)
    assert request(chat) == ["Hello", "ok", "Book Paris", "ok", "Book Rome"]


async def test_the_id_of_the_newest_checkpoint_may_be_given(chat: Chat, booked: list[str]) -> None:
    trips = Trips(chat, booked)
    trips.use(call("confirm", "Oslo"), "Sent.", call("book", "Paris"), "Done.")
    chat.say("Confirm Oslo")
    trips.config = chat.agent.get_state(trips.config).config

    chat.agent.invoke({"messages": [HumanMessage("Book Paris")]}, trips.config)
    assert request(chat) == ["Confirm Oslo", "", "Sent.", "Sent.", "Book Paris"]
    trips.config = chat.agent.get_state(chat.memory.config("alice", "first")).config
    await trips.approve()

    assert booked == ["Oslo confirmed", "Paris"]
    assert said(chat) == ["Confirm Oslo", "Sent.", "Book Paris", "Done."]


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize("second", ["approve", "approve by id", "reject"])
async def test_a_second_click_with_the_checkpoint_id_of_what_waited_runs_nothing(
    chat: Chat,
    db: Database[Document],
    booked: list[str],
    second: str,
    api: str,
    durability: str,
) -> None:
    trips = Trips(chat, booked)
    trips.use(call("book", "Paris"), "Done.", "TWICE", "ok")
    chat.say("Book Paris")
    trips.config = chat.agent.get_state(trips.config).config
    by_id = trips.waiting() if second == "approve by id" else None
    await trips.approve(by_id, api, durability=durability)
    before = threads(db)

    with pytest.raises(ValueError, match="no branches"):
        await trips.approve(by_id, api, second.split()[0], durability)

    assert booked == ["Paris"] and len(chat.model.requests) == 2
    assert said(chat) == ["Book Paris", "Done."] and threads(db) == before
    chat.say("Thanks")
    assert request(chat) == ["Book Paris", "", "Paris is booked.", "Done.", "Thanks"]


async def test_two_tools_can_be_approved_one_by_one_with_the_same_checkpoint_id(
    chat: Chat, booked: list[str]
) -> None:
    trips = Trips(chat, booked, "per_call")
    both = [*call("book", "Paris").tool_calls, *call("book", "Rome").tool_calls]
    trips.use(AIMessage("", tool_calls=both), "Done.")
    chat.say("Book Paris and Rome")
    state = chat.agent.get_state(trips.config)
    trips.config = state.config
    first, second = state.interrupts

    await trips.approve(first.id)
    assert booked == ["Paris"]
    await trips.approve(second.id)

    assert booked == ["Paris", "Rome"]


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
@pytest.mark.parametrize("how", ["run again", "changed"])
async def test_nothing_else_makes_a_branch_either(
    chat: Chat, booked: list[str], how: str, durability: Any
) -> None:
    """Else what was approved once would wait again, and the next click would book again."""
    trips = Trips(chat, booked)
    trips.use(call("book", "Paris"), "Done.")
    chat.say("Book Paris")
    waited = chat.agent.get_state(trips.config).config
    await trips.approve()

    with pytest.raises(ValueError, match="no branches"):
        if how == "run again":
            chat.agent.invoke(None, waited, durability=durability)
        else:
            chat.agent.update_state(waited, {"messages": [AIMessage("A NOTE")]})
    with pytest.raises(ValueError, match="no turn to go on with"):
        await trips.approve()

    assert booked == ["Paris"]


async def test_a_message_from_an_earlier_checkpoint_does_not_end_a_turn_that_waits(
    chat: Chat, booked: list[str]
) -> None:
    trips = Trips(chat, booked)
    chat.say("Hello")
    earlier = chat.agent.get_state(trips.config).config
    trips.use(call("book", "Paris"), "Done.")
    chat.say("Book Paris")

    with pytest.raises(ValueError, match="no branches"):
        chat.agent.invoke({"messages": [HumanMessage("Hi")]}, earlier)
    await trips.approve()

    assert booked == ["Paris"] and said(chat) == ["Hello", "ok", "Book Paris", "Done."]


def test_a_call_without_a_checkpoint_id_reads_one_checkpoint(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("Hello")

    with profiled(db, "checkpoints") as operations:
        chat.say("Thanks")

    assert len([o for o in operations if o["op"] == "query"]) == 1


async def test_a_thread_that_a_refused_message_made_again_is_left_as_it_is(chat: Chat) -> None:
    hello = HumanMessage("Hello")
    chat.say(hello)
    paris = await Slow(chat, "Book Paris", ["Paris is booked."]).begun()
    chat.say("No, Rome")
    await paris.finish()
    with pytest.raises(ValueError, match="no new message"):
        chat.say(hello)
    note = {"messages": [AIMessage("A NOTE")]}
    chat.agent.update_state(chat.memory.config("alice", "first"), note)

    chat.say("Thanks")

    both = ["Book Paris", "Paris is booked.", "No, Rome", "ok"]
    assert request(chat) == ["Hello", "ok", *both, "A NOTE", "Thanks"]


@pytest.mark.parametrize("how", ["is sent again", "was forgotten"])
def test_a_reply_to_two_messages_stays_with_the_other_when_one(chat: Chat, how: str) -> None:
    home = HumanMessage("I live in Paris.")
    chat.use(replies=["Noted.", "ok", "ok"])
    chat.say([home, HumanMessage("Find me a hotel.")])

    if how == "is sent again":
        chat.saver.delete_thread(chat.memory.config("alice", "first")["configurable"]["thread_id"])
        chat.say(home)
        assert request(chat) == ["Find me a hotel.", "Noted.", "I live in Paris."]
    else:
        [paris] = chat.memory.current_facts("alice")
        chat.memory.forget("alice", chat.memory.preview("alice", paris.id), keep="all")
        chat.say("Thanks")
        assert request(chat) == ["Find me a hotel.", "Noted.", "Thanks"]


# What else may happen meanwhile


@pytest.mark.parametrize("last", ["the one that fails", "the one that works"])
async def test_a_turn_that_fails_beside_one_that_works_takes_nothing_with_it(
    chat: Chat, last: str
) -> None:
    chat.say("Hello")
    message = HumanMessage("Book Paris")
    paris = await Slow(chat, message, down()).begun()
    rome = await Slow(chat, "No, Rome", ["Rome it is."]).begun()

    if last == "the one that works":
        with pytest.raises(RuntimeError, match="the model is down"):
            await paris.finish()
    await rome.finish()
    if last == "the one that fails":
        with pytest.raises(RuntimeError, match="the model is down"):
            await paris.finish()

    chat.say(message)
    assert request(chat) == ["Hello", "ok", "No, Rome", "Rome it is.", "Book Paris"]
    chat.saver.delete_thread(chat.memory.config("alice", "first")["configurable"]["thread_id"])
    chat.say("Thanks")
    later = ["No, Rome", "Rome it is.", "Book Paris", "ok"]
    assert request(chat) == ["Hello", "ok", *later, "Thanks"], "it stands where it was answered"


async def test_a_forget_during_two_turns_ends_the_one_that_runs(chat: Chat) -> None:
    chat.say("I have a cat.")
    message = HumanMessage("Book Paris")
    paris = await Slow(chat, message, ["LOST"]).begun()
    chat.use(replies=["Rome it is.", "ok", "ok"])
    chat.say("No, Rome")
    [cat] = chat.memory.current_facts("alice")

    chat.memory.forget("alice", chat.memory.preview("alice", cat.id), keep="all")
    with pytest.raises(ForgottenError):
        await paris.finish()

    chat.say("Thanks")
    assert request(chat) == ["No, Rome", "Rome it is.", "Thanks"]
    chat.say(message)
    assert request(chat) == ["No, Rome", "Rome it is.", "Thanks", "ok", "Book Paris"]


async def test_a_fact_said_earlier_never_replaces_one_said_later(chat: Chat) -> None:
    paris = await Slow(chat, "I live in Paris.", ["ok"]).begun()
    chat.say("I live in Rome.")
    [rome] = chat.memory.current_facts("alice")

    await paris.finish()

    first, second = chat.memory.current_facts("alice")
    assert (first.text, second) == ("Lives in Paris", rome), "both are current, with their dates"
    assert first.time < rome.time
    chat.say("I live in Oslo.")
    assert [fact.text for fact in chat.memory.current_facts("alice")] == ["Lives in Oslo"]


def test_a_healthy_turn_counts_the_replies_once_in_an_index(
    chat: Chat, db: Database[Document]
) -> None:
    for n in range(20):
        chat.use()
        chat.say(f"{n}")

    with profiled(db) as operations:
        chat.say("Hello")

    counts = [o for o in operations if o["command"].get("pipeline", [{}])[-1].get("$group")]
    [count] = counts
    assert "IXSCAN" in count["planSummary"] or "COUNT_SCAN" in count["planSummary"]
    assert (count["docsExamined"], count["keysExamined"]) == (0, 20)
    assert len(request(chat)) == 41


async def test_an_approval_looks_for_a_newer_message_in_an_index(
    chat: Chat, db: Database[Document], booked: list[str]
) -> None:
    for n in range(9):
        chat.say(f"{n}")
    trips = Trips(chat, booked)
    trips.use(call("book", "Paris"), "Done.")
    chat.say("Book Paris")

    with profiled(db) as operations:
        await trips.approve()

    [check] = [o for o in operations if "began" in o["command"].get("filter", {})]
    assert (check["planSummary"][:6], check["docsExamined"]) == ("IXSCAN", 0)
    assert booked == ["Paris"]

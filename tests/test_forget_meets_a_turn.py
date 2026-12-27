"""A forget while a turn runs, waits or is about to be sent again by an open tab."""

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from conftest import (
    LOOK_UP,
    MONGODB_URI,
    Chat,
    Document,
    ScriptedModel,
    approve,
    ask_first,
    extract,
    scripted_extractor,
    wait_for_search,
    weather,
)
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command, Overwrite
from pymongo import AsyncMongoClient, MongoClient, ReadPreference
from pymongo.database import Database
from pymongo.monitoring import CommandListener
from pymongo.read_concern import ReadConcern
from raw_scan import places_holding

from agent_with_memory import Fact, ForgottenError, Memory, NewFact, UserMemoryMiddleware

THE_FACT = "Lives in Paris"


def forget(memory: Memory, text: str = THE_FACT, keep: Sequence[str] = ()) -> None:
    [fact] = [fact for fact in memory.current_facts("alice") if fact.text == text]
    memory.forget("alice", memory.preview("alice", fact.id), keep)


def request(chat: Chat) -> list[str]:
    """The texts that the model was sent last, without the memories."""
    return [message.text.split("</memory>")[-1] for message in chat.model.requests[-1]]


def sent_paris(chat: Chat, number: int) -> bool:
    return "Paris" in "\n".join(message.text for message in chat.model.requests[number])


class Finds:
    """An extractor that also takes the fact from a question, as a real model may."""

    def __init__(self) -> None:
        self.read: list[str] = []

    def __call__(
        self, message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> list[NewFact]:
        self.read.append(message)
        known = any(fact.text == THE_FACT for fact in current_facts)
        return [NewFact(THE_FACT)] if "Paris" in message and not known else []


# An open tab that sends its old history


HOME = HumanMessage("I live in Paris.", id="q1")
FOOD = HumanMessage("Living in Paris, where do I eat?", id="q2")
ART = HumanMessage("And museums?", id="q3")


def talked(chat: Chat, extractor: Finds, *questions: HumanMessage) -> list[AnyMessage]:
    """The history that the caller holds after these turns."""
    replies = [AIMessage(f"Reply {n}", id=f"r{n}") for n in range(1, len(questions) + 1)]
    chat.use(extractor, replies)
    for question in questions:
        chat.say(question)
    return [message for pair in zip(questions, replies, strict=True) for message in pair]


def test_after_a_forget_the_old_questions_of_a_whole_history_are_not_asked_again(
    chat: Chat, db: Database[Document]
) -> None:
    extractor = Finds()
    history = talked(chat, extractor, HOME, FOOD, ART)
    before = chat.memory.events("alice", "first")
    assert places_holding("Paris", db) >= {"memory.text", "memory.statement"}, "the scan is blind"
    forget(chat.memory)
    extractor.read.clear()
    chat.use(extractor, [AIMessage("Sunny.", id="r4"), AIMessage("Yes.", id="r5")])
    new = HumanMessage("Is it raining?", id="q4")

    chat.say([*history, new])

    assert request(chat) == ["Is it raining?"]
    assert extractor.read == ["Is it raining?"]
    assert chat.memory.current_facts("alice") == []
    after = {event.id: event for event in chat.memory.events("alice", "first")}
    assert [after[q.id or ""].answered_by for q in (FOOD, ART)] == [
        event.answered_by for event in before if event.id in (FOOD.id, ART.id)
    ]

    chat.say([*history, new, AIMessage("Sunny.", id="r4"), HumanMessage("Sure?", id="q5")])

    assert request(chat) == ["Is it raining?", "Sunny.", "Sure?"]
    assert extractor.read == ["Is it raining?", "Sure?"]


def test_a_reply_that_is_kept_after_a_deleted_one_stays_with_its_question(chat: Chat) -> None:
    extractor = Finds()
    history = talked(chat, extractor, HOME, FOOD, ART)
    forget(chat.memory, keep=["r3"])
    extractor.read.clear()
    chat.use(extractor)

    chat.say([*history, HumanMessage("Bye", id="q4")])

    assert request(chat) == ["And museums?", "Reply 3", "Bye"]
    assert extractor.read == ["Bye"]


def test_a_question_whose_reply_was_forgotten_is_answered_already_when_sent_alone(
    chat: Chat,
) -> None:
    extractor = Finds()
    talked(chat, extractor, HOME, FOOD)
    forget(chat.memory)
    extractor.read.clear()
    chat.use(extractor)

    for _ in range(2):
        with pytest.raises(ValueError, match="reply was forgotten is answered already"):
            chat.say(FOOD)

    assert (chat.model.requests, extractor.read) == ([], [])
    assert chat.memory.current_facts("alice") == []
    chat.say(HumanMessage(FOOD.text, id="again"))
    assert request(chat) == [FOOD.text]


def test_of_several_messages_in_one_call_none_is_asked_again(chat: Chat) -> None:
    extractor = Finds()
    home, far = HumanMessage("I live in Paris.", id="q1"), HumanMessage("Is it far?", id="q2")
    chat.use(extractor, [AIMessage("No.", id="r1")])
    chat.say([home, far])
    forget(chat.memory)
    extractor.read.clear()
    chat.use(extractor)

    chat.say([home, far, AIMessage("No.", id="r1"), HumanMessage("Bye", id="q3")])

    assert request(chat) == ["Bye"]
    assert extractor.read == ["Bye"]


class Meanwhile(AgentMiddleware[Any, Any, Any]):
    """Does something in one hook of a turn, at its nth call, as another process may."""

    def __init__(self, hook: str, act: Callable[[], object], nth: int = 1) -> None:
        super().__init__()
        self._hook, self._act, self._left = hook, act, nth

    def _count(self, hook: str) -> None:
        if hook == self._hook:
            self._left -= 1
            if not self._left:
                self._act()

    def before_model(self, state: Any, runtime: Any) -> None:
        self._count("before the model")

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        self._count("during the model")
        return handler(request)

    async def abefore_model(self, state: Any, runtime: Any) -> None:
        await asyncio.to_thread(self._count, "before the model")

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        await asyncio.to_thread(self._count, "during the model")
        return await handler(request)


def test_a_question_with_two_replies_is_not_asked_again_after_one_is_forgotten(chat: Chat) -> None:
    extractor = Finds()
    talked(chat, extractor, HOME)  # The fact comes from here, so this message goes with it.
    first = Chat(chat.memory, chat.saver)
    chat.use(extractor, [AIMessage("Paris?", id="first")])
    meanwhile = Meanwhile("during the model", lambda: chat.say(FOOD))
    first.use(extractor, [AIMessage("Paris!", id="last")], others=[meanwhile])
    first.say(FOOD)  # Its reply is stored last, and so `answered_by` names it.
    forget(chat.memory, keep=["first"])
    extractor.read.clear()
    chat.use(extractor)

    chat.say([FOOD, AIMessage("Paris?", id="first"), HumanMessage("Bye", id="q4")])

    assert request(chat) == [FOOD.text, "Paris?", "Bye"]
    # A thread that holds the question would hide it: nothing of it would be new.
    chat.saver.delete_thread(chat.memory.config("alice", "first")["configurable"]["thread_id"])
    with pytest.raises(ValueError, match="reply was forgotten is answered already"):
        chat.say(FOOD)
    assert extractor.read == ["Bye"]


# A turn that runs


def calls(name: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": {}, "id": name}])


class Tools:
    """Two tools that say that they ran. The first does something meanwhile."""

    def __init__(self, act: Callable[[], object] = lambda: None) -> None:
        self.ran: list[str] = []

        @tool
        def look() -> str:
            """Look."""
            self.ran.append("look")
            act()
            return "Looked."

        @tool
        def book() -> str:
            """Book."""
            self.ran.append("book")
            return "Booked."

        self.all = [look, book]
        self.replies: list[AIMessage | str] = [calls("look"), calls("book"), "Done."]


TOLD = r"Something was forgotten.*Send the message again.*tools that ran"


async def run(graph: Any, api: str, given: Any, config: Any) -> None:
    if api == "invoke":
        graph.invoke(given, config)
    else:
        await graph.ainvoke(given, config)


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize("whole", [False, True], ids=["a fact", "the user"])
async def test_a_forget_during_a_tool_ends_the_turn_before_anything_more(
    chat: Chat, db: Database[Document], api: str, whole: bool
) -> None:
    chat.say("I live in Paris.")

    def act() -> None:
        chat.memory.forget_user("alice") if whole else forget(chat.memory)

    tools = Tools(act)
    chat.use(replies=tools.replies, tools=tools.all)
    given = {"messages": [HumanMessage("Book it.")]}

    with pytest.raises(ForgottenError, match=TOLD):
        await run(chat.agent, api, given, chat.memory.config("alice", "first"))

    assert sent_paris(chat, 0), "the scan is blind"
    assert tools.ran == ["look"]
    assert len(chat.model.requests) == 1
    assert places_holding("Paris", db) == set()


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize(
    ("hook", "nth", "ran", "sent"),
    [("during the model", 1, [], 1), ("before the model", 2, ["look"], 1)],
    ids=["before a tool", "before a model call"],
)
async def test_a_forget_between_two_steps_stops_the_next(
    chat: Chat, api: str, hook: str, nth: int, ran: list[str], sent: int
) -> None:
    chat.say("I live in Paris.")
    tools = Tools()
    meanwhile = Meanwhile(hook, lambda: forget(chat.memory), nth)
    chat.use(replies=tools.replies, tools=tools.all, others=[meanwhile])

    with pytest.raises(ForgottenError, match=TOLD):
        await run(
            chat.agent,
            api,
            {"messages": [HumanMessage("Book it.")]},
            chat.memory.config("alice", "first"),
        )

    assert sent_paris(chat, 0), "the scan is blind"
    assert (tools.ran, len(chat.model.requests)) == (ran, sent)


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_a_summary_is_not_made_of_what_was_forgotten_during_a_tool(
    chat: Chat, api: str
) -> None:
    """SummarizationMiddleware calls its model before ours is asked for the next call."""
    chat.say("I live in Paris.")
    summaries = ScriptedModel(messages=iter(["IN SHORT"] * 9))
    summarizes = SummarizationMiddleware(summaries, trigger=("messages", 3), keep=("messages", 2))
    tools = Tools(lambda: forget(chat.memory))
    chat.use(replies=tools.replies, tools=tools.all, others=[summarizes])
    config = chat.memory.config("alice", "first")

    with pytest.raises(ForgottenError):
        await run(chat.agent, api, {"messages": [HumanMessage("Book it in Paris.")]}, config)

    before = str(summaries.requests[0])
    assert "Paris" in before, "the scan is blind: nothing was summarized before the forget"
    assert len(summaries.requests) == 1


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_a_turn_that_goes_on_after_a_pause_stops_too(chat: Chat, api: str) -> None:
    chat.say("I live in Paris.")
    chat.use(replies=[LOOK_UP], tools=[weather], others=[ask_first()])
    chat.say("Is it raining?")
    tools = Tools()
    stops = Meanwhile("during the model", lambda: forget(chat.memory))
    chat.use(replies=tools.replies[1:], tools=[weather, *tools.all], others=[ask_first(), stops])
    decision = Command[Any](resume={"decisions": [{"type": "approve"}]})

    with pytest.raises(ForgottenError, match=TOLD):
        await run(chat.agent, api, decision, chat.memory.config("alice", "first"))

    assert sent_paris(chat, 0), "the scan is blind"
    assert (tools.ran, len(chat.model.requests)) == ([], 1)


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_a_sub_graph_stops_too(chat: Chat, api: str) -> None:
    chat.say("I live in Paris.")
    tools = Tools(lambda: forget(chat.memory))
    saver, chat.saver = chat.saver, None  # type: ignore[assignment]
    chat.use(replies=tools.replies, tools=tools.all)
    graph = StateGraph(MessagesState).add_node("agent", chat.agent).add_edge(START, "agent")
    outer = graph.compile(checkpointer=saver)
    given = {"messages": [HumanMessage("Book it.")]}

    with pytest.raises(ForgottenError, match=TOLD):
        await run(outer, api, given, chat.memory.config("alice", "first"))

    assert (tools.ran, len(chat.model.requests)) == (["look"], 1)


def test_after_a_forget_no_further_message_of_the_turn_is_given_to_the_extractor(
    chat: Chat,
) -> None:
    chat.say("I live in Paris.")
    read: list[str] = []

    def extractor(message: str, **_: Any) -> list[NewFact]:
        read.append(message)
        forget(chat.memory)
        return []

    chat.use(extractor)

    chat.say([HumanMessage("One"), HumanMessage("Two")])

    assert read == ["One"]
    assert [event.text for event in chat.memory.failed_extractions("alice")] == ["One", "Two"]


# What the user said is not lost


def saved_by_extract(chat: Chat, text: str) -> None:
    [event] = [event for event in chat.memory.failed_extractions("alice") if event.text == text]
    extract(chat, event.id, NewFact("Is allergic to nuts"))
    assert [fact.text for fact in chat.memory.current_facts("alice")] == ["Is allergic to nuts"]
    assert event.id not in [e.id for e in chat.memory.failed_extractions("alice")]


ALLERGY = "I am allergic to nuts. What can I cook?"


def test_a_message_of_a_failed_turn_is_listed_and_can_be_extracted(chat: Chat) -> None:
    chat.fail(ALLERGY)
    chat.say("Never mind.")

    saved_by_extract(chat, ALLERGY)


async def test_a_message_of_a_cancelled_turn_is_listed_and_can_be_extracted(chat: Chat) -> None:
    started = asyncio.Event()

    class Hangs(AgentMiddleware[Any, Any, Any]):
        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            started.set()
            await asyncio.sleep(60)

    chat.use(others=[Hangs()])
    given: Any = {"messages": [HumanMessage(ALLERGY)]}
    turn = asyncio.create_task(chat.agent.ainvoke(given, chat.memory.config("alice", "first")))
    await started.wait()
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn
    chat.use()
    chat.say("Never mind.")

    saved_by_extract(chat, ALLERGY)


def test_a_message_that_was_overtaken_while_it_waited_is_listed(chat: Chat) -> None:
    chat.use(replies=[LOOK_UP], tools=[weather], others=[ask_first()])
    chat.say(ALLERGY)
    assert [e.text for e in chat.memory.failed_extractions("alice")] == [ALLERGY], "it waits"
    chat.use(tools=[weather], others=[ask_first()])
    chat.say("Never mind.")
    with pytest.raises(ValueError, match="no turn to go on with"):
        approve(chat, "first")

    saved_by_extract(chat, ALLERGY)


def test_a_message_that_is_sent_again_is_listed_until_its_facts_are_stored(chat: Chat) -> None:
    listed: list[list[str]] = []
    again = HumanMessage(ALLERGY)
    chat.fail(again)
    look = Meanwhile(
        "during the model",
        lambda: listed.append([e.text for e in chat.memory.failed_extractions("alice")]),
    )
    chat.use(others=[look])

    chat.say(again)

    assert listed == [[ALLERGY]]
    assert chat.memory.failed_extractions("alice") == []


# The preview


def test_the_preview_lists_a_reply_that_was_sent_the_fact_in_an_earlier_try(chat: Chat) -> None:
    chat.say("I live in Paris.")
    question = HumanMessage("Where should I eat?")

    def killed(message: str, **_: Any) -> list[NewFact]:
        raise KeyboardInterrupt  # The process dies when the reply is stored.

    chat.use(killed, ["Try the bistro."])
    with pytest.raises(KeyboardInterrupt):
        chat.say(question, conversation="food")
    chat.use()
    chat.say("I live in Rome.")
    chat.use(replies=["Try the trattoria."])
    chat.say(question, conversation="food")
    [paris] = [
        fact
        for fact in chat.memory.fact_history("alice", chat.memory.current_facts("alice")[0].id)
        if fact.text == THE_FACT
    ]

    preview = chat.memory.preview("alice", paris.id)

    assert "Try the bistro." in [one.reply.text for one in preview.replies]


# What LangGraph stores


class Overwrites(AgentMiddleware[Any, Any, Any]):
    """Puts messages in the thread past its reducer, before ours sees them."""

    def __init__(self, messages: list[AnyMessage]) -> None:
        super().__init__()
        self._messages = messages

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"messages": Overwrite([*self._messages, *state["messages"]])}


def test_a_forgotten_message_in_an_overwrite_is_not_checkpointed(
    chat: Chat, db: Database[Document]
) -> None:
    home = HumanMessage("I live in Paris.", id="home")
    chat.say(home)
    assert places_holding("Paris", db) >= {"checkpoints.checkpoint"}, "the scan is blind"
    forget(chat.memory)
    chat.use()
    agent = create_agent(
        ScriptedModel(messages=iter(["ok"])),
        middleware=[Overwrites([home]), UserMemoryMiddleware(chat.memory, scripted_extractor)],
        checkpointer=chat.saver,
    )

    agent.invoke({"messages": [HumanMessage("Hello")]}, chat.memory.config("alice", "first"))

    assert places_holding("Paris", db) == set()


class Commits(CommandListener):
    """Keeps the write concern of each commit."""

    def __init__(self) -> None:
        self.concerns: list[Any] = []

    def started(self, event: Any) -> None:
        if event.command_name == "commitTransaction":
            self.concerns.append(event.command.get("writeConcern"))

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


@pytest.mark.parametrize("w", [1, "majority"])
def test_a_transaction_asks_for_a_majority_whatever_the_client_says(
    db: Database[Document], w: int | str
) -> None:
    """An address from Atlas has `w=majority`, which PyMongo must not send inside a transaction."""
    commits = Commits()
    client = MongoClient[Document](MONGODB_URI, w=w, event_listeners=[commits])
    chat = Chat(Memory(client[db.name]["memory"]))

    chat.say("I live in Paris.")
    forget(chat.memory)

    assert commits.concerns and all(c == {"w": "majority"} for c in commits.concerns)


class Deletes(CommandListener):
    """Keeps the write concern of every delete of whole threads."""

    def __init__(self) -> None:
        self.concerns: list[object] = []

    def started(self, event: Any) -> None:
        threads = event.command.get("delete") in ("checkpoints", "checkpoint_writes")
        if threads and "$in" in str(event.command["deletes"]):
            self.concerns.append(event.command.get("writeConcern"))

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


@pytest.mark.parametrize(
    "settings",
    [
        {
            "w": 1,
            "journal": True,
            "wTimeoutMS": 5000,
            "readConcernLevel": "majority",
            "readPreference": "secondaryPreferred",
        },
        {"w": 1, "readConcernLevel": "linearizable"},
    ],
    ids=["majority", "linearizable"],
)
def test_whatever_concerns_the_client_has_memory_works(
    db: Database[Document], settings: dict[str, Any]
) -> None:
    """An address from a real app may set any of them. The saver keeps them, Memory does not."""
    deletes = Deletes()
    client = MongoClient[Document](MONGODB_URI, event_listeners=[deletes], **settings)
    chat = Chat(Memory(client[db.name]["memory"]))
    chat.use(lambda message, **context: [NewFact(f"Owns book {n}") for n in range(20)])
    chat.say("Remember my books.", conversation="before")
    chat.use(lambda message, **context: [NewFact("Allergic to shellfish")])
    chat.say("I am allergic to shellfish.", conversation="before")
    wait_for_search(db)
    chat.use(replies=[LOOK_UP, "Dry."], tools=[weather], others=[ask_first()])

    chat.say("Shellfish and rain?")
    approve(chat, "first")

    event = chat.memory.events("alice", "first")[0]
    assert event.receipt and event.receipt.search == "text" and event.answered_by
    forget(chat.memory, "Allergic to shellfish")
    assert len(chat.memory.current_facts("alice")) == 20
    assert deletes.concerns and all(c == {"w": "majority"} for c in deletes.concerns)


def test_an_async_client_is_refused_when_memory_is_made() -> None:
    collection = AsyncMongoClient[Document](MONGODB_URI, connect=False)["any"]["memory"]

    with pytest.raises(TypeError, match="not of an AsyncMongoClient"):
        Memory(collection)  # type: ignore[arg-type]


# Old histories in which the forgotten reply was what told old messages from new ones


def test_a_question_that_had_failed_is_not_asked_again_after_a_forget(chat: Chat) -> None:
    extractor = Finds()
    history = talked(chat, extractor, HOME)
    chat.fail(FOOD)
    chat.use(extractor, [AIMessage("Eat.", id="r2")])
    chat.say(ART)
    forget(chat.memory)
    extractor.read.clear()
    chat.use(extractor)

    chat.say([*history, FOOD, ART, AIMessage("Eat.", id="r2"), HumanMessage("Bye", id="q4")])

    assert extractor.read == ["Bye"]
    assert chat.memory.current_facts("alice") == []


def test_a_question_is_old_if_the_caller_holds_its_forgotten_reply(chat: Chat) -> None:
    """The question has a later reply that is kept, so only the history tells that it is old."""
    extractor = Finds()
    talked(chat, extractor, HOME)
    first = Chat(chat.memory, chat.saver)
    chat.use(extractor, [AIMessage("Paris?", id="first")])
    meanwhile = Meanwhile("during the model", lambda: chat.say(FOOD))
    first.use(extractor, [AIMessage("Paris!", id="last")], others=[meanwhile])
    first.say(FOOD)
    forget(chat.memory, keep=["last"])
    extractor.read.clear()
    chat.use(extractor)

    chat.say([FOOD, AIMessage("Paris?", id="first"), HumanMessage("Bye", id="q4")])

    assert extractor.read == ["Bye"]


def test_a_summary_before_a_forgotten_reply_is_not_taken_for_the_users(chat: Chat) -> None:
    extractor = Finds()
    talked(chat, extractor, HOME)
    forget(chat.memory)
    extractor.read.clear()
    chat.use(extractor)
    summary = HumanMessage("In short: they live in Paris.", id="sum")

    chat.say([summary, AIMessage("Reply 1", id="r1"), HumanMessage("Bye", id="q4")])

    assert extractor.read == ["Bye"]
    assert chat.memory.current_facts("alice") == []


def test_an_old_history_is_answered_in_another_conversation_after_a_forget(chat: Chat) -> None:
    extractor = Finds()
    history = talked(chat, extractor, HOME, FOOD)
    forget(chat.memory)
    extractor.read.clear()
    chat.use(extractor)

    chat.say([*history, HumanMessage("Bye", id="q4")], conversation="second")

    assert request(chat) == ["Bye"]
    assert extractor.read == ["Bye"]


# The last look before a call, and the one after it


class ForgetsAt(CommandListener):
    """Forgets just before MongoDB is sent the first command that holds this."""

    def __init__(self, memory: Memory) -> None:
        self.memory, self.part = memory, ""

    def started(self, event: Any) -> None:
        if self.part and self.part in str(event.command):
            self.part = ""
            forget(self.memory)

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
@pytest.mark.parametrize(
    ("part", "ran"),
    [("'began': {'$gt'", []), ("]}, 'kind': 'fact'", ["look"])],
    ids=["at the look for a newer message", "at the read of what was recalled"],
)
async def test_a_forget_during_the_reads_of_a_resumed_turn_is_seen(
    chat: Chat, db: Database[Document], api: str, part: str, ran: list[str]
) -> None:
    chat.say("I live in Paris.")
    asks = HumanInTheLoopMiddleware(interrupt_on={"look": True})
    paused = Tools()
    chat.use(replies=paused.replies, tools=paused.all, others=[asks])
    chat.say("Book it.")
    forgets = ForgetsAt(chat.memory)
    listened = MongoClient[Document](MONGODB_URI, event_listeners=[forgets])
    resumed = Chat(Memory(listened[db.name]["memory"]))
    tools = Tools()
    resumed.use(replies=tools.replies[1:], tools=tools.all, others=[asks])
    decision = Command[Any](resume={"decisions": [{"type": "approve"}]})
    config = resumed.memory.config("alice", "first")
    forgets.part = part

    with pytest.raises(ForgottenError, match=TOLD):
        await run(resumed.agent, api, decision, config)

    assert not forgets.part, "nothing was forgotten"
    assert (tools.ran, resumed.model.requests) == (ran, [])


class Guard(AgentMiddleware[Any, Any, Any]):
    """Sends the history to a model of its own after each call of the agent's."""

    def __init__(self) -> None:
        super().__init__()
        self.looked = 0

    def after_model(self, state: Any, runtime: Any) -> None:
        self.looked += 1


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
async def test_no_hook_runs_after_a_model_call_that_a_forget_overtook(chat: Chat, api: str) -> None:
    chat.say("I live in Paris.")
    guard = Guard()
    chat.use(others=[guard, Meanwhile("during the model", lambda: forget(chat.memory))])
    config = chat.memory.config("alice", "first")

    with pytest.raises(ForgottenError, match=TOLD):
        await run(chat.agent, api, {"messages": [HumanMessage("Hi.")]}, config)

    assert (len(chat.model.requests), guard.looked) == (1, 0)


# The preview, and how Memory reads


def test_the_preview_lists_a_reply_that_was_sent_any_of_the_facts(chat: Chat) -> None:
    chat.say("I have a cat.", conversation="one")
    chat.say("I have a dog.", conversation="two")
    chat.say("Which pets?", conversation="three")
    asked = chat.memory.events("alice", "three")[-1]

    for fact in chat.memory.current_facts("alice"):
        replies = chat.memory.preview("alice", fact.id).replies
        assert asked.id in [reply.reply.id for reply in replies], fact.text


class Reads(CommandListener):
    """Keeps how each read outside a transaction asks to be read."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, Any]] = []

    def started(self, event: Any) -> None:
        if event.command_name in ("find", "aggregate") and "autocommit" not in event.command:
            collection = event.command[event.command_name]
            self.asked.append((collection, event.command.get("readConcern")))

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


def test_memory_reads_neither_as_the_client_prefers_nor_with_its_concern(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    reads = Reads()
    client = MongoClient[Document](
        MONGODB_URI,
        readPreference="secondaryPreferred",
        readConcernLevel="majority",
        event_listeners=[reads],
    )
    memory = Memory(client[db.name]["memory"])

    forget(memory)

    assert {collection for collection, _ in reads.asked} >= {"memory", "checkpoints"}
    for collection, concern in reads.asked:
        assert concern is None, collection
    # On a direct connection the driver writes one read preference for all, so the commands cannot
    # show it: ask what Memory reads through, the threads too.
    for handle in (memory._collection, memory._keys._database):
        assert handle.read_preference == ReadPreference.PRIMARY
        assert handle.read_concern == ReadConcern()

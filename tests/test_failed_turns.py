"""What is left after a reply or an extraction fails, and how each is tried again."""

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from conftest import (
    LOOK_UP,
    Chat,
    Document,
    Nudge,
    ScriptedModel,
    approve,
    ask_first,
    down,
    scripted_extractor,
    turn_of,
    weather,
)
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import Overwrite
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import ServerSelectionTimeoutError

from agent_with_memory import Event, Fact, Memory, NewFact, UserMemoryMiddleware
from agent_with_memory.turn import Turn


def request(chat: Chat) -> list[str]:
    """The texts that the model was sent last, without the memories."""
    return [message.text.split("</memory>")[-1] for message in chat.model.requests[-1]]


def said(chat: Chat, conversation: str = "first") -> list[str]:
    return [event.text for event in chat.memory.events("alice", conversation)]


def current(chat: Chat, user: str = "alice") -> list[str]:
    return [fact.text for fact in chat.memory.current_facts(user)]


def delete_thread(chat: Chat, conversation: str = "first") -> None:
    thread = chat.memory.config("alice", conversation)["configurable"]["thread_id"]
    chat.saver.delete_thread(thread)


# A failed reply


def test_a_failed_message_sent_again_is_answered_and_stored_once(chat: Chat) -> None:
    chat.say("Hello")
    question = HumanMessage("Where should I eat?")
    chat.fail(question)
    [*_, failed] = chat.memory.events("alice", "first")
    assert (failed.text, failed.answered_by) == ("Where should I eat?", None)

    chat.use(replies=["Try the bistro."])
    chat.say(question)

    assert request(chat) == ["Hello", "ok", "Where should I eat?"]
    *_, asked, reply = chat.memory.events("alice", "first")
    assert said(chat) == ["Hello", "ok", "Where should I eat?", "Try the bistro."]
    assert (asked.id, asked.time, asked.answered_by) == (failed.id, failed.time, reply.id)


def test_a_retry_recalls_again(chat: Chat) -> None:
    question = HumanMessage("Where should I eat?")
    chat.fail(question)
    chat.say("I live in Paris.", conversation="second")

    chat.say(question)

    assert "Lives in Paris" in chat.model.last_request
    [paris] = chat.memory.current_facts("alice")
    receipt = chat.memory.events("alice", "first")[0].receipt
    assert receipt and [seen.id for seen in receipt.facts] == [paris.id]


@tool
def broken_tool() -> str:
    """Never works."""
    raise RuntimeError("the tool is down")


class Breaks(AgentMiddleware[Any, Any, Any]):
    """Fails after the model has replied, before the reply is stored."""

    def after_agent(self, state: Any, runtime: Any) -> None:
        raise RuntimeError("another middleware is down")


class Stops(AgentMiddleware[Any, Any, Any]):
    """Ends the turn although the model has just called a tool."""

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"jump_to": "end"}


CALL = AIMessage("I CALL", tool_calls=[{"name": "broken_tool", "args": {}, "id": "1"}])

FAILURES: dict[str, dict[str, Any]] = {
    "the model is down": {"replies": down()},
    "the model is down after a tool": {"replies": down(LOOK_UP), "tools": [weather]},
    "the tool is down": {"replies": [CALL], "tools": [broken_tool]},
    "another middleware is down": {"replies": ["LOST"], "others": [Breaks()]},
    "never approved": {"replies": [LOOK_UP], "tools": [weather], "others": [ask_first()]},
    "stopped at a tool call": {"replies": [LOOK_UP], "tools": [weather], "others": [Stops()]},
    "an empty reply": {"replies": [""]},
    "a blank reply": {"replies": [" \n"]},
}


@pytest.mark.parametrize("again", [False, True], ids=["then a new message", "then a retry"])
@pytest.mark.parametrize("how", FAILURES)
@pytest.mark.parametrize("before", [["Hello", "ok"], []], ids=["second turn", "first turn"])
def test_a_failed_turn_never_reaches_the_next_request(
    chat: Chat, before: list[str], how: str, again: bool
) -> None:
    if before:
        chat.say("Hello")
    setup = FAILURES[how]
    if isinstance(setup["replies"], Iterator):
        setup = {**setup, "replies": down(*([LOOK_UP] if "tools" in setup else []))}
    chat.use(**setup)
    question = HumanMessage("Is it raining?")
    try:
        chat.say(question)
    except RuntimeError as error:
        assert "is down" in str(error)

    chat.use(replies=["Yes.", "Bye."], tools=[weather, broken_tool])
    chat.say(question if again else "And now?")

    asked = "Is it raining?" if again else "And now?"
    assert request(chat) == [*before, asked]
    assert said(chat) == [*before, *dict.fromkeys(["Is it raining?", asked]), "Yes."]
    chat.say("Thanks")
    assert request(chat) == [*before, asked, "Yes.", "Thanks"]


def test_failed_messages_are_answered_in_the_order_they_are_sent_again(chat: Chat) -> None:
    first, second = HumanMessage("One"), HumanMessage("Two")
    chat.fail(first)
    chat.fail(second)
    chat.use(replies=["to one", "to three", "to two", "ok"])

    chat.say(first)
    assert request(chat) == ["One"]
    chat.say("Three")
    chat.say(second)
    assert request(chat) == ["One", "to one", "Three", "to three", "Two"]

    delete_thread(chat)
    chat.say("Four")
    assert request(chat) == ["One", "to one", "Three", "to three", "Two", "to two", "Four"]


@pytest.mark.parametrize(
    ("failed", "sent", "answered"),
    [
        ([1, 2], [1, 2], ["1", "2"]),
        ([1, 2], [2], ["2"]),
        ([1, 2], [1], ["1"]),
        ([1], [1, 2], ["1", "2"]),
        ([1], [2, 3], ["2", "3"]),
        ([1, 2], [2, 3], ["2", "3"]),
    ],
    ids=str,
)
def test_after_a_failure_a_turn_holds_exactly_what_is_sent(
    chat: Chat, failed: list[int], sent: list[int], answered: list[str]
) -> None:
    messages = {n: HumanMessage(str(n)) for n in (1, 2, 3)}
    chat.say("Hello")
    chat.fail([messages[n] for n in failed])

    chat.say([messages[n] for n in sent])

    assert request(chat) == ["Hello", "ok", *answered]
    events = chat.memory.events("alice", "first")
    assert [e.text for e in events if e.role == "user" and e.answered_by] == ["Hello", *answered]
    assert len(said(chat)) == len(set(failed) | set(sent)) + 3


@pytest.mark.parametrize("again", [False, True], ids=["then a new message", "then a retry"])
@pytest.mark.parametrize("replies", [[], [LOOK_UP]], ids=["at once", "after a tool"])
def test_what_other_middleware_added_to_a_failed_turn_is_not_taken_for_the_users(
    chat: Chat, replies: list[AIMessage], again: bool
) -> None:
    question = HumanMessage("Is it raining?")
    chat.use(replies=down(*replies), tools=[weather], others=[Nudge()])
    with pytest.raises(RuntimeError, match="the model is down"):
        chat.say(question)
    assert "Be brief." in chat.model.last_request
    chat.use()
    chat.say("Be brief.", conversation="second")
    assert "Be brief." in said(chat, "second"), "the scan is blind"

    chat.say(question if again else "And now?")

    assert request(chat) == ["Is it raining?" if again else "And now?"]
    assert "Be brief." not in said(chat)


class Summarizes(AgentMiddleware[Any, Any, Any]):
    """Puts a summary, as the user, in place of all but the last message."""

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"messages": Overwrite([HumanMessage("A SUMMARY"), state["messages"][-1]])}


@pytest.mark.parametrize("again", [False, True], ids=["then a new message", "then a retry"])
def test_a_summary_from_a_failed_turn_is_not_taken_for_the_users(chat: Chat, again: bool) -> None:
    chat.say("Hello")
    question = HumanMessage("Is it raining?")
    chat.use(replies=down(), others=[Summarizes()])
    with pytest.raises(RuntimeError, match="the model is down"):
        chat.say(question)
    assert request(chat) == ["A SUMMARY", "Is it raining?"]
    chat.use()
    chat.say("A SUMMARY", conversation="second")
    assert "A SUMMARY" in said(chat, "second"), "the scan is blind"

    chat.say(question if again else "And now?")

    assert request(chat) == ["Hello", "ok", "Is it raining?" if again else "And now?"]
    assert "A SUMMARY" not in said(chat)


def test_a_copy_of_the_message_from_the_agents_state_can_be_sent_again(chat: Chat) -> None:
    chat.fail("Are you there?")
    copy = chat.agent.get_state(chat.memory.config("alice", "first")).values["messages"]

    chat.say(copy)

    assert request(chat) == ["Are you there?"]
    assert said(chat) == ["Are you there?", "ok"]


def test_a_message_that_was_answered_is_refused_and_the_conversation_goes_on(chat: Chat) -> None:
    hello = HumanMessage("Hello")
    chat.say(hello)

    for again in (hello, hello, HumanMessage("Edited", id=hello.id)):
        with pytest.raises(ValueError, match="no new message"):
            chat.say(again)

    assert len(chat.model.requests) == 1
    chat.say("Bye")
    assert request(chat) == ["Hello", "ok", "Bye"]
    assert said(chat) == ["Hello", "ok", "Bye", "ok"]


class MemoryWithout(Memory):
    """One step of each turn always fails."""

    def __init__(self, step: str, db: Database[Document]) -> None:
        super().__init__(db["memory"])
        self._step = step

    def _turn(self, config: RunnableConfig) -> Turn:
        def fails(*args: Any) -> None:
            raise ConnectionError(f"{self._step} is down")

        turn = super()._turn(config)
        setattr(turn, self._step, fails)
        return turn


def recall_is_down(chat: Chat, db: Database[Document]) -> Chat:
    return Chat(MemoryWithout("recall", db), chat.saver)


def writing_is_down(chat: Chat, db: Database[Document]) -> Chat:
    return Chat(MemoryWithout("remember", db), chat.saver)


def storage_is_down(chat: Chat, db: Database[Document]) -> Chat:
    nowhere = MongoClient[Document]("mongodb://127.0.0.1:1", serverSelectionTimeoutMS=1)
    return Chat(Memory(nowhere[db.name]["memory"]), chat.saver)


@pytest.mark.parametrize("then", ["resent", "retyped", "another", "approved"])
@pytest.mark.parametrize("before", ["new", "answered", "open", "paused"])
@pytest.mark.parametrize("breaks", [storage_is_down, writing_is_down, recall_is_down])
def test_after_a_turn_that_could_not_begin_the_conversation_goes_on_from_the_completed_turns(
    chat: Chat,
    db: Database[Document],
    breaks: Callable[[Chat, Database[Document]], Chat],
    before: str,
    then: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if before != "new":
        chat.use(replies=[LOOK_UP, "Rain."], tools=[weather])
        chat.say("Is it raining?")
    if before == "open":
        chat.fail("LOST")
    asks: Any = {"tools": [weather], "others": [ask_first()]}
    if before == "paused":
        chat.use(replies=[LOOK_UP], **asks)
        chat.say("And tomorrow?")
    earlier = said(chat)
    home = HumanMessage("I live in Paris.")

    broken = breaks(chat, db)
    turn_of(chat.memory)  # Now, so that the saver has nothing to wait for either.
    with monkeypatch.context() as patch:
        if breaks is storage_is_down:
            patch.setattr("agent_with_memory.time_limits.PATIENCE", 1e-6)
        with pytest.raises((ServerSelectionTimeoutError, ConnectionError, TimeoutError)):
            broken.say(home)
    assert broken.model.requests == []
    stored = ["I live in Paris."] if breaks is recall_is_down else []
    assert said(chat) == [*earlier, *stored], "a stored message stays stored"

    chat.use(**asks)
    if then == "approved":
        with pytest.raises(ValueError, match="no turn to go on with"):
            approve(chat, "first")
        assert chat.model.requests == []
    message = {"resent": home, "retyped": HumanMessage(home.text)}.get(then, HumanMessage("Bye"))
    chat.say(message)

    completed = [] if before == "new" else ["Is it raining?", "Rain."]
    assert request(chat) == [*completed, message.text]
    times = {"resent": 1, "retyped": len(stored) + 1}.get(then, len(stored))
    assert said(chat).count("I live in Paris.") == times
    assert current(chat) == (["Lives in Paris"] if then in ("resent", "retyped") else [])

    chat.say("And then?")
    assert request(chat) == [*completed, message.text, "ok", "And then?"]


def test_a_refused_message_ends_a_paused_turn(chat: Chat) -> None:
    chat.say(HumanMessage("Hers", id="hers"), user="bob")
    chat.say("Hello")
    chat.use(replies=[LOOK_UP], tools=[weather], others=[ask_first()])
    chat.say("Is it raining?")
    chat.use(tools=[weather], others=[ask_first()])
    with pytest.raises(ValueError, match="already taken"):
        chat.say(HumanMessage("Mine", id="hers"))

    with pytest.raises(ValueError, match="no turn to go on with"):
        approve(chat, "first")
    chat.say("Bye")

    assert request(chat) == ["Hello", "ok", "Bye"]


def test_after_a_turn_that_could_not_begin_an_empty_call_has_nothing_to_try_again(
    chat: Chat, db: Database[Document]
) -> None:
    home = HumanMessage("I live in Paris.")
    chat.fail(home)
    with pytest.raises(ConnectionError):
        recall_is_down(chat, db).say([])

    with pytest.raises(ValueError, match="no new message"):
        chat.say([])
    assert chat.model.requests == []
    chat.say(home)

    assert request(chat) == ["I live in Paris."]


def test_history_that_came_with_a_failed_first_call_is_not_kept(
    chat: Chat, db: Database[Document]
) -> None:
    def call() -> list[AnyMessage]:
        return [HumanMessage("Sent as history"), AIMessage("Sure."), HumanMessage("Hello")]

    with pytest.raises(ConnectionError):
        writing_is_down(chat, db).say(call())
    chat.say(call())

    assert request(chat) == ["Sent as history", "Sure.", "Hello"]


class Ends(AgentMiddleware[Any, Any, Any]):
    """Ends the turn before the model is called."""

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"jump_to": "end"}


@pytest.mark.parametrize("before", ["new", "answered", "open"])
def test_an_error_is_raised_also_if_other_middleware_ends_the_turn(
    chat: Chat, db: Database[Document], before: str
) -> None:
    chat.say(HumanMessage("Hers", id="hers"), user="bob")
    if before != "new":
        chat.say("Hello")
    if before == "open":
        chat.fail("LOST")
    chat.use(others=[Ends()])
    with pytest.raises(ValueError, match="already taken"):
        chat.say(HumanMessage("Mine", id="hers"))
    broken = recall_is_down(chat, db)
    broken.use(others=[Ends()])
    with pytest.raises(ConnectionError, match="recall is down"):
        broken.say("Hello again")
    with pytest.raises(ValueError, match="no turn to go on with"):
        approve(broken, "first")

    assert "Hello again" in said(chat)
    chat.use()
    chat.say("Bye")
    assert request(chat) == [*([] if before == "new" else ["Hello", "ok"]), "Bye"]


def test_a_turn_with_an_empty_reply_still_gives_facts(chat: Chat) -> None:
    chat.use(replies=[""])
    chat.say("I live in Paris.")

    assert current(chat) == ["Lives in Paris"]


def test_a_message_reaches_the_model_with_all_that_the_caller_put_on_it(chat: Chat) -> None:
    chat.say(HumanMessage("Hello", additional_kwargs={"channel": "phone"}))

    [sent] = chat.model.requests[-1]
    assert sent.additional_kwargs["channel"] == "phone"


def test_a_turn_that_crashed_after_its_reply_was_stored_can_be_tried_again(chat: Chat) -> None:
    def killed(message: str, **context: Any) -> list[NewFact]:
        raise KeyboardInterrupt

    hello = HumanMessage("Hello")
    chat.use(killed, ["Hey."])
    with pytest.raises(KeyboardInterrupt):
        chat.say(hello)
    assert chat.memory.events("alice", "first")[0].extraction_failed, "it is marked beforehand"

    chat.use(replies=["Hi.", "ok"])
    chat.say(hello)
    assert request(chat) == ["Hello"]

    chat.say("Bye")
    assert request(chat) == ["Hello", "Hey.", "Hi.", "Bye"], "both answers were given"


# A thread is a cache


def test_a_deleted_thread_starts_again_from_the_completed_turns(chat: Chat) -> None:
    chat.use(replies=[LOOK_UP, "Rain.", "ok", "ok"], tools=[weather])
    chat.say("Is it raining?")
    chat.say([HumanMessage("I live in Paris."), HumanMessage("I have a cat.")])
    chat.fail("LOST")
    chat.say("Elsewhere", conversation="second")
    chat.say("Not hers", user="bob")
    delete_thread(chat)

    chat.say("Hello")
    chat.say("Bye")

    turns = ["Is it raining?", "Rain.", "I live in Paris.", "I have a cat.", "ok", "Hello", "ok"]
    assert request(chat) == [*turns, "Bye"]
    kinds = [message.type for message in chat.model.requests[-1]]
    assert kinds == ["human", "ai", "human", "human", "ai", "human", "ai", "human"]


def test_a_picture_is_named_when_the_conversation_is_read_back(chat: Chat) -> None:
    """Providers refuse a message without text, and the picture itself is not stored."""
    chat.say(HumanMessage([{"type": "image", "url": "https://example.com/cat.png"}]))
    delete_thread(chat)

    chat.say("Hello")

    assert request(chat) == ["[no text]", "ok", "Hello"]


def test_what_a_caller_puts_before_the_first_message_is_kept(chat: Chat) -> None:
    chat.agent.invoke(
        {
            "messages": [
                SystemMessage("Be kind"),
                HumanMessage("Hi"),
                AIMessage("Hello"),
                HumanMessage("Bye"),
            ]
        },
        chat.memory.config("alice", "first"),
    )

    assert request(chat) == ["Be kind", "Hi", "Hello", "Bye"]
    assert said(chat) == ["Bye", "ok"]


def test_a_caller_that_sends_the_whole_conversation_repeats_nothing(chat: Chat) -> None:
    hello, reply = HumanMessage("Hello"), AIMessage("ok", id="reply")
    chat.use(replies=[reply, "ok"])
    chat.say(hello)
    delete_thread(chat)

    chat.agent.invoke(
        {"messages": [hello, reply, HumanMessage("Bye")]}, chat.memory.config("alice", "first")
    )

    assert request(chat) == ["Hello", "ok", "Bye"]
    assert said(chat) == ["Hello", "ok", "Bye", "ok"]


def test_a_conversation_that_is_read_back_is_not_streamed_as_new(chat: Chat) -> None:
    chat.use(replies=["OLD", "NEW"])
    chat.say("Hello")
    delete_thread(chat)

    stream = chat.agent.stream(
        {"messages": [HumanMessage("Bye")]},
        chat.memory.config("alice", "first"),
        stream_mode="messages",
    )

    assert "".join(message.text for message, _ in stream) == "NEW"  # type: ignore[union-attr]
    assert request(chat) == ["Hello", "OLD", "Bye"]


@tool(return_direct=True)
def answer() -> str:
    """Answers the user itself."""
    return "FROM THE TOOL"


def test_a_tools_result_can_be_the_reply(chat: Chat) -> None:
    call = AIMessage("", tool_calls=[{"name": "answer", "args": {}, "id": "1"}])
    chat.use(replies=[call, "ok", "ok"], tools=[answer])
    chat.say("Hello")
    chat.say("Next")
    assert request(chat) == ["Hello", "", "FROM THE TOOL", "Next"], "the thread was good"

    delete_thread(chat)
    chat.say("Bye")

    assert request(chat) == ["Hello", "FROM THE TOOL", "Next", "ok", "Bye"]


# Several messages in one call


def test_every_message_of_a_call_is_stored_and_gives_its_own_facts(chat: Chat) -> None:
    chat.use(replies=["Hi.", "Fine.", "Yes."])
    chat.say("Hello")
    chat.say("How are you?")
    chat.say("Still there?", conversation="second")
    heard: list[tuple[str, str | None]] = []

    def extractor(message: str, **context: Any) -> list[NewFact]:
        heard.append((message, context["previous_reply"]))
        return scripted_extractor(message, **context)

    chat.use(extractor, ["Noted."])
    chat.say([HumanMessage("I live in Paris."), HumanMessage("I have a cat.")])

    *_, home, pet, reply = chat.memory.events("alice", "first")
    assert (home.text, pet.text, reply.text) == ("I live in Paris.", "I have a cat.", "Noted.")
    assert home.time < pet.time
    assert home.answered_by == pet.answered_by == reply.id
    assert heard == [("I live in Paris.", "Fine."), ("I have a cat.", "Fine.")]
    facts = {fact.text: fact.source for fact in chat.memory.current_facts("alice")}
    assert facts == {"Lives in Paris": home.id, "Has a cat": pet.id}


def test_a_message_can_correct_one_from_the_same_call(chat: Chat) -> None:
    chat.say([HumanMessage("I live in Paris."), HumanMessage("I live in Rome.")])

    assert current(chat) == ["Lives in Rome"]


def test_a_failed_extraction_does_not_stop_the_next_message(chat: Chat) -> None:
    def extractor(message: str, **context: Any) -> list[NewFact]:
        if "Paris" in message:
            raise RuntimeError("the extractor is down")
        return scripted_extractor(message, **context)

    chat.use(extractor)
    chat.say([HumanMessage("I live in Paris."), HumanMessage("I have a cat.")])

    home, pet, _ = chat.memory.events("alice", "first")
    assert (home.extraction_failed, pet.extraction_failed) == (True, False)
    assert current(chat) == ["Has a cat"]


def test_the_last_message_of_a_call_carries_the_memories_and_the_receipt(chat: Chat) -> None:
    chat.say("I live in Paris.", conversation="second")

    chat.say([HumanMessage("Hello"), HumanMessage("Where should I eat?")])

    first, last = chat.model.requests[-1]
    assert first.text == "Hello"
    assert last.text.startswith("<memory>") and "Lives in Paris" in last.text
    hello, question, _ = chat.memory.events("alice", "first")
    assert hello.receipt is None
    assert question.receipt and len(question.receipt.facts) == 1


# A failed extraction


def fails_once(extractor: Callable[..., Sequence[NewFact]]) -> Callable[..., Sequence[NewFact]]:
    failed: list[str] = []

    def failing(message: str, **context: Any) -> Sequence[NewFact]:
        if message not in failed:
            failed.append(message)
            raise RuntimeError("the extractor is down")
        return extractor(message, **context)

    return failing


def retry(chat: Chat, message: Event, extractor: Any = scripted_extractor) -> None:
    UserMemoryMiddleware(chat.memory, extractor).extract("alice", message.id)


def test_a_failed_extraction_can_be_tried_again_alone(chat: Chat) -> None:
    chat.say("Hello")
    chat.use(fails_once(scripted_extractor))
    chat.say("I live in Paris.")
    failed = chat.memory.events("alice", "first")[2]
    assert failed.extraction_failed and current(chat) == []
    heard: list[Any] = []

    def extractor(message: str, **context: Any) -> list[NewFact]:
        heard.append((message, context["previous_reply"]))
        return scripted_extractor(message, **context)

    retry(chat, failed, extractor)

    assert heard == [("I live in Paris.", "ok")]
    [paris] = chat.memory.current_facts("alice")
    assert (paris.text, paris.source, paris.time) == ("Lives in Paris", failed.id, failed.time)
    assert not chat.memory.events("alice", "first")[2].extraction_failed
    assert len(chat.model.requests) == 1, "the model was not asked again"


def test_a_retry_that_fails_says_so_and_loses_nothing(chat: Chat) -> None:
    chat.use(fails_once(scripted_extractor))
    chat.say("I live in Paris.")
    message = chat.memory.events("alice", "first")[0]
    before = chat.memory.current_facts("alice")

    with pytest.raises(RuntimeError, match="the extractor is down"):
        retry(chat, message, fails_once(scripted_extractor))

    assert chat.memory.events("alice", "first")[0].extraction_failed
    assert chat.memory.current_facts("alice") == before


def test_a_late_retry_adds_and_does_not_replace_a_newer_fact(chat: Chat) -> None:
    chat.use(fails_once(scripted_extractor))
    chat.say("I live in Paris.")
    chat.use()
    chat.say("I live in Rome.")
    failed = chat.memory.events("alice", "first")[0]

    retry(chat, failed)

    assert current(chat) == ["Lives in Paris", "Lives in Rome"]
    paris, rome = chat.memory.current_facts("alice")
    assert paris.time < rome.time and rome.changes == ()


def test_only_a_users_own_message_can_be_extracted(chat: Chat) -> None:
    chat.say("I live in Paris.")
    asked, reply = chat.memory.events("alice", "first")
    [paris] = chat.memory.current_facts("alice")

    for user, id in [("bob", asked.id), ("alice", reply.id), ("alice", paris.id), ("alice", "?")]:
        with pytest.raises(ValueError, match="no message"):
            UserMemoryMiddleware(chat.memory, scripted_extractor).extract(user, id)

    assert chat.memory.events("alice", "first") == [asked, reply]
    assert chat.memory.current_facts("alice") == [paris]


def test_a_repeated_extraction_changes_nothing_it_finds_again(chat: Chat) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    rome = chat.memory.current_facts("alice")
    chat.say("I have a cat.")
    history = chat.memory.fact_history("alice", rome[0].id)
    before = chat.memory.current_facts("alice")
    message = chat.memory.events("alice", "first")[2]

    retry(chat, message)

    assert chat.memory.current_facts("alice") == before
    assert chat.memory.fact_history("alice", rome[0].id) == history


def test_an_extraction_that_breaks_off_changes_nothing_and_can_be_tried_again(chat: Chat) -> None:
    chat.say("I live in Paris.")
    before = chat.memory.current_facts("alice")
    refused = "\ud800"  # Not Unicode, so MongoDB refuses it as an id after the fact is stored.
    chat.use(lambda message, **_: [NewFact("Lives in Rome", replaces=(before[0].id, refused))])

    chat.say("I live in Rome.")

    assert chat.memory.current_facts("alice") == before
    failed = chat.memory.events("alice", "first")[2]
    assert failed.extraction_failed
    retry(chat, failed)
    [rome] = chat.memory.current_facts("alice")
    history = chat.memory.fact_history("alice", rome.id)
    assert [fact.text for fact in history] == ["Lives in Rome", "Lives in Paris"]


def test_a_retry_takes_back_what_the_earlier_attempt_replaced(chat: Chat) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    [rome] = chat.memory.current_facts("alice")
    [_, paris] = chat.memory.fact_history("alice", rome.id)
    offered: list[str] = []

    def extractor(message: str, *, current_facts: Sequence[Fact], **_: Any) -> list[NewFact]:
        offered.extend(fact.text for fact in current_facts)
        return [NewFact("Likes Rome")]

    retry(chat, chat.memory.events("alice", "first")[2], extractor)

    assert offered == ["Lives in Paris"], "as it was before this message"
    assert current(chat) == ["Likes Rome", "Lives in Paris"]
    [reopened] = chat.memory.fact_history("alice", paris.id)
    assert (reopened.current, reopened.changes) == (True, ())


def test_a_retry_that_replaces_less_gives_the_rest_back(chat: Chat) -> None:
    chat.use(lambda message, **context: [NewFact("Is a cook"), NewFact("Has a cat")])
    chat.say("I am a cook with a cat.")
    cat, cook = chat.memory.current_facts("alice")
    found = NewFact("Moved to the sea", replaces=(cook.id, cat.id))
    chat.use(lambda message, **context: [found])
    chat.say("I moved to the sea.")
    [moved] = chat.memory.current_facts("alice")

    less = NewFact("Moved to the sea", replaces=(cook.id,))
    retry(chat, chat.memory.events("alice", "first")[2], lambda message, **context: [less])

    sea, *others = chat.memory.current_facts("alice")
    assert (sea, others) == (moved, [cat])
    [closed] = chat.memory.fact_history("alice", cook.id)
    assert [change.replaced_by for change in closed.changes] == [sea.id]
    other = NewFact("Moved to the sea", replaces=(cat.id,))
    retry(chat, chat.memory.events("alice", "first")[2], lambda message, **context: [less, other])
    assert current(chat) == ["Moved to the sea"] * 2


def test_a_retry_takes_back_only_its_own_replacements(chat: Chat) -> None:
    chat.say("I live in Paris.")
    [paris] = chat.memory.current_facts("alice")
    chat.say("I live in Rome.")
    chat.memory.restore("alice", paris.id)
    chat.use(lambda message, **context: [NewFact("Lives in Oslo", replaces=(paris.id,))])
    chat.say("I live in Oslo.")
    [closed] = chat.memory.fact_history("alice", paris.id)
    assert not closed.current

    retry(chat, chat.memory.events("alice", "first")[2], lambda message, **context: [])

    assert current(chat) == ["Lives in Oslo"]
    assert chat.memory.fact_history("alice", paris.id) == [closed]


@pytest.mark.parametrize("later", ["a later message replaced it", "the user restored it"])
@pytest.mark.parametrize(
    "again",
    [[], [NewFact("Lives in Rome, Italy")], [NewFact("Lives in Rome")]],
    ids=["finds nothing", "reworded", "the same"],
)
def test_an_extraction_is_not_repeated_once_its_facts_have_changed(
    chat: Chat, later: str, again: list[NewFact]
) -> None:
    for city in ("Paris", "Rome", "Berlin"):
        chat.say(f"I live in {city}.")
    [berlin] = chat.memory.current_facts("alice")
    [_, rome, paris] = chat.memory.fact_history("alice", berlin.id)
    if later == "the user restored it":
        chat.memory.restore("alice", rome.id)
    before = chat.memory.current_facts("alice")
    history = chat.memory.fact_history("alice", berlin.id)
    message = next(e for e in chat.memory.events("alice", "first") if e.id == rome.source)
    with pytest.raises(RuntimeError, match="the extractor is down"):
        retry(chat, message, fails_once(scripted_extractor))

    replaces = tuple(NewFact(fact.text, replaces=(paris.id,)) for fact in again)
    retry(chat, message, lambda message, **context: replaces)

    assert chat.memory.current_facts("alice") == before
    assert chat.memory.fact_history("alice", berlin.id) == history
    assert not any(event.extraction_failed for event in chat.memory.events("alice", "first"))


def test_one_changed_fact_is_enough_to_leave_all_of_a_message_as_they_are(chat: Chat) -> None:
    two = [NewFact("Lives in Rome"), NewFact("Has a cat")]
    chat.use(extractor=lambda message, **context: two)
    chat.say("I live in Rome with my cat.")
    chat.use()
    chat.say("I live in Berlin.")
    before = current(chat)
    assert sorted(before) == ["Has a cat", "Lives in Berlin"]

    [message, *_] = chat.memory.events("alice", "first")
    retry(chat, message, lambda message, **context: [])

    assert current(chat) == before


def test_a_retried_extraction_that_finds_nothing_removes_the_earlier_facts(chat: Chat) -> None:
    chat.say("I live in Oslo.", user="bob")
    chat.say("I live in Paris.")
    chat.say("I have a cat.")

    retry(chat, chat.memory.events("alice", "first")[0], lambda message, **context: [])

    assert current(chat) == ["Has a cat"]
    assert current(chat, "bob") == ["Lives in Oslo"]


def test_a_retried_reply_does_not_store_its_facts_twice(chat: Chat) -> None:
    chat.say("I live in Paris.")
    move = HumanMessage("I live in Rome.")
    chat.fail(move)
    message = chat.memory.events("alice", "first")[2]
    retry(chat, message)
    before = chat.memory.current_facts("alice")

    chat.say(move)

    assert [fact.text for fact in before] == ["Lives in Rome"]
    assert chat.memory.current_facts("alice") == before


# A fact the user restored


def test_a_message_said_before_a_restore_cannot_replace_the_restored_fact(chat: Chat) -> None:
    chat.say("I live in Paris.")
    [paris] = chat.memory.current_facts("alice")
    chat.say("I live in Rome.")
    chat.use(fails_once(scripted_extractor))
    chat.say("I live in Oslo.", conversation="failed")
    chat.fail(failed_reply := HumanMessage("I live in Lima."), conversation="retried")
    chat.use(replies=[LOOK_UP], tools=[weather], others=[ask_first()])
    chat.say("I live in Bonn.", conversation="paused")
    chat.memory.restore("alice", paris.id)

    retry(chat, chat.memory.events("alice", "failed")[0])
    assert "Lives in Paris" in current(chat)
    chat.use()
    chat.say(failed_reply, conversation="retried")
    assert "Lives in Paris" in current(chat)
    chat.use(replies=["ok"], tools=[weather], others=[ask_first()])
    approve(chat, "paused")
    assert "Lives in Paris" in current(chat)

    chat.use()
    chat.say("I live in Cairo.")
    assert current(chat) == ["Lives in Cairo"], "said after the restore"


# Message ids come from the caller


def place(chat: Chat, taken: str) -> HumanMessage:
    """Take an id in one of the ways it can be taken, and give a message that claims it."""
    chat.say(HumanMessage("A private word", id="hers"), user="bob", conversation="first")
    chat.say(HumanMessage("Elsewhere", id="other"), conversation="second")
    chat.use(replies=[AIMessage("ok", id="reply")])
    chat.say(HumanMessage("I have a cat.", id="mine"))
    chat.use()
    [fact] = [f for f in chat.memory.current_facts("alice") if f.text == "Has a cat"]
    ids = {"another user": "hers", "another conversation": "other", "a reply": "reply"}
    # The same text as well, so that only the owner, the conversation or the role is different.
    texts = {"another user": "A private word", "another conversation": "Elsewhere", "a reply": "ok"}
    return HumanMessage(texts.get(taken, fact.text), id=ids.get(taken, fact.id))


@pytest.mark.parametrize("taken", ["another user", "another conversation", "a reply", "a fact"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside another message"])
def test_a_message_whose_id_is_taken_is_refused_and_the_conversation_goes_on(
    chat: Chat, db: Database[Document], taken: str, beside: bool
) -> None:
    claim = place(chat, taken)
    before = list(db["memory"].find().sort("_id"))

    for _ in range(2):
        with pytest.raises(ValueError, match="already taken") as refused:
            chat.say([HumanMessage("Hi", id="hi"), claim] if beside else claim)

        assert "private" not in str(refused.value) and "bob" not in str(refused.value)
        assert refused.value.__cause__ is None and refused.value.__context__ is None
        assert chat.model.requests == []
        after = db["memory"].find({"_id": {"$ne": "hi"}}).sort("_id")
        assert list(after) == before, "the other message is as it was"
    chat.say("Bye")

    assert request(chat) == ["I have a cat.", "ok", "Bye"]


def test_a_failed_message_cannot_be_sent_again_with_another_text(chat: Chat) -> None:
    chat.fail(HumanMessage("I live in Paris.", id="home"))

    with pytest.raises(ValueError, match="already taken"):
        chat.say(HumanMessage("I live in Rome.", id="home"))

    assert said(chat) == ["I live in Paris."]
    assert current(chat) == []


class Fails(AgentMiddleware[Any, Any, Any]):
    """Listed before memory, so it runs after the reply is stored, as a last step that fails."""

    def after_agent(self, state: Any, runtime: Any) -> None:
        raise ConnectionError("MongoDB changed its primary")


def test_a_message_that_has_its_reply_although_the_turn_failed_is_said_to_have_one(
    chat: Chat,
) -> None:
    memory = UserMemoryMiddleware(chat.memory, scripted_extractor)
    model = ScriptedModel(messages=iter(["ok"]))
    chat.agent = create_agent(model, middleware=[Fails(), memory], checkpointer=chat.saver)
    hello = HumanMessage("Hello", id="hello")
    with pytest.raises(ConnectionError):
        chat.say(hello)
    [asked, _] = chat.memory.events("alice", "first")
    assert asked.answered_by, "the reply is stored although the turn raised"
    chat.use()

    with pytest.raises(ValueError, match=r"have its reply.*answered_by.*memory\.events"):
        chat.say(hello)

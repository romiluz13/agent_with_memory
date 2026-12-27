"""What a user deletes is gone: from the facts, the messages and the LangGraph checkpoints."""

import asyncio
import contextvars
import multiprocessing
import os
import signal
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import timedelta
from typing import Any

import pytest
from conftest import (
    LOOK_UP,
    MONGODB_URI,
    Chat,
    Document,
    Meanings,
    ScriptedModel,
    approve,
    ask_first,
    extract,
    turn_of,
    weather,
)
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from proxy import Proxy
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.monitoring import CommandListener
from raw_scan import places_holding

from agent_with_memory import Fact, ForgottenError, Memory, NewFact, PreviewChangedError

IN_MEMORY = {"memory.text", "memory.statement"}  # A message, and a fact.
EVERYWHERE = {*IN_MEMORY, "checkpoints.checkpoint", "checkpoint_writes.value"}
THREADS = ("checkpoints", "checkpoint_writes")


def the_fact(memory: Memory, text: str = "Lives in Paris") -> Fact:
    [fact] = [fact for fact in memory.current_facts("alice") if fact.text == text]
    return fact


def forget(memory: Memory, text: str = "Lives in Paris") -> None:
    """Delete a fact with every reply that may repeat it."""
    memory.forget("alice", memory.preview("alice", the_fact(memory, text).id), keep=())


def said(chat: Chat, conversation: str = "first", user: str = "alice") -> list[str]:
    return [event.text for event in chat.memory.events(user, conversation)]


def request(chat: Chat) -> list[str]:
    """The texts that the model was sent last, without the memories."""
    return [message.text.split("</memory>")[-1] for message in chat.model.requests[-1]]


# Gone


def test_a_forgotten_fact_is_in_no_document_and_the_conversation_goes_on(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("Hello")
    chat.use(replies=["Paris is nice.", "You live in Paris.", "ok"])
    chat.say("I live in Paris.")
    chat.say("Where do I live?")
    chat.say("I have a cat.", conversation="second")
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    forget(chat.memory)

    assert places_holding("Paris", db) == set()
    assert said(chat) == ["Hello", "ok", "Where do I live?"]
    chat.use()
    chat.say("And now?")
    assert "Has a cat" in chat.model.last_request
    chat.say("Bye")
    assert request(chat) == ["Hello", "ok", "And now?", "ok", "Bye"], "what remains, in order, once"


def test_after_a_summary_a_forget_leaves_no_text(chat: Chat, db: Database[Document]) -> None:
    model = ScriptedModel(messages=iter(["THEY SPOKE OF Paris"] * 9))
    summarizes = SummarizationMiddleware(model, trigger=("messages", 3), keep=("messages", 1))
    chat.use(replies=["Noted."] * 4, others=[summarizes])
    for text in ("I live in Paris.", "Hello", "And now?"):
        chat.say(text)
    summary = chat.agent.get_state(chat.memory.config("alice", "first")).values["messages"][0]
    assert "THEY SPOKE OF Paris" in summary.text, "there is no summary, so this shows nothing"
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    forget(chat.memory)

    assert places_holding("Paris", db) == set()


class AfterTheModel(AgentMiddleware[Any, Any, Any]):
    """Does something when the model has answered and its reply is not stored yet."""

    def __init__(self, act: Callable[[], object]) -> None:
        super().__init__()
        self._act = act

    def after_model(self, state: Any, runtime: Any) -> None:
        self._act()


class Meanwhile(AgentMiddleware[Any, Any, Any]):
    """Does something during one of the model calls of a turn, as another process may."""

    def __init__(self, act: Callable[[], object], call: int = 1) -> None:
        super().__init__()
        self._act, self._calls_left = act, call

    def _count(self) -> None:
        self._calls_left -= 1
        if not self._calls_left:
            self._act()

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        self._count()
        return handler(request)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        await asyncio.to_thread(self._count)
        return await handler(request)


async def run(graph: Any, api: str, message: HumanMessage, config: Any, durability: Any) -> None:
    given = {"messages": [message]}
    if api == "invoke":
        graph.invoke(given, config, durability=durability)
    elif api == "ainvoke":
        await graph.ainvoke(given, config, durability=durability)
    else:
        async for _ in graph.astream(given, config, durability=durability):
            pass


@pytest.mark.parametrize(
    ("api", "durability", "conversation", "call"),
    [
        ("invoke", "sync", "first", 1),
        ("invoke", "async", "new", 2),
        ("invoke", "exit", "first", 2),
        ("ainvoke", "sync", "new", 2),
        ("ainvoke", "async", "first", 1),
        ("astream", "async", "first", 2),
        ("astream", "exit", "new", 1),
    ],
)
async def test_a_turn_that_runs_during_a_forget_leaves_nothing_and_says_so(
    chat: Chat, db: Database[Document], api: str, durability: Any, conversation: str, call: int
) -> None:
    chat.say("I live in Paris.")
    seen: list[set[str]] = []

    def act() -> None:
        seen.append(places_holding("Paris", db))
        forget(chat.memory)

    quoting = AIMessage("Paris? LET ME LOOK", tool_calls=[*LOOK_UP.tool_calls] * 2)
    chat.use(replies=[quoting, "Paris."], tools=[weather], others=[Meanwhile(act, call)])
    config = chat.memory.config("alice", conversation)

    with pytest.raises(ForgottenError, match="Something was forgotten"):
        await run(chat.agent, api, HumanMessage("Where do I live?"), config, durability)

    assert seen and seen[0] >= EVERYWHERE, "the scan is blind"
    assert places_holding("Paris", db) == set()
    assert [db[name].count_documents({}) for name in THREADS] == [0, 0], "nor an empty thread"
    [*_, asked] = chat.memory.events("alice", conversation)
    assert (asked.text, asked.answered_by) == ("Where do I live?", None)
    chat.use()
    chat.say("And now?", conversation=conversation)
    assert request(chat) == ["And now?"]


@pytest.mark.parametrize("keeps_history", [None, True], ids=["one run", "a history of its own"])
@pytest.mark.parametrize("when", ["before the sub-graph", "in the sub-graph"])
def test_a_sub_graph_goes_on_with_the_key_of_its_run(
    chat: Chat, db: Database[Document], keeps_history: bool | None, when: str
) -> None:
    chat.say("I live in Paris.")
    before = when == "before the sub-graph"

    def first(state: MessagesState) -> dict[str, Any]:
        if before:
            forget(chat.memory)
        return {}

    others = [] if before else [Meanwhile(lambda: forget(chat.memory))]
    saver, chat.saver = chat.saver, keeps_history  # type: ignore[assignment]
    chat.use(replies=["Paris."], others=others)
    graph = StateGraph(MessagesState).add_node("first", first).add_node("agent", chat.agent)
    outer = graph.add_edge(START, "first").add_edge("first", "agent").compile(checkpointer=saver)
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    question = HumanMessage("Do I live in Paris?")
    with pytest.raises(ForgottenError):
        outer.invoke({"messages": [question]}, chat.memory.config("alice", "first"))

    # The question itself was stored if it came before the forget, and does not belong to the fact.
    assert places_holding("Paris", db) == (set() if before else {"memory.text"})


@pytest.mark.parametrize("moment", ["the message", "the reply", "the facts"])
@pytest.mark.parametrize("conversation", ["first", "new"])
def test_nothing_that_is_written_after_a_forget_is_stored(
    chat: Chat, db: Database[Document], moment: str, conversation: str
) -> None:
    """The forget comes just before each of the three, and the turn began before it."""
    chat.say("I live in Paris.")
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    def extractor(message: str, **_: Any) -> list[NewFact]:
        if moment == "the facts":
            forget(chat.memory)
        return [NewFact("Is from Paris")]

    # A run first reads the user's key, then what they have forgotten, and then the thread.
    thread_is_read = Before("find", 3, lambda: forget(chat.memory))
    slow = Chat(slowed(db, thread_is_read) if moment == "the message" else chat.memory)
    others = [AfterTheModel(lambda: forget(chat.memory))] if moment == "the reply" else []
    slow.use(extractor, ["Paris, still."], others=others)

    if moment == "the facts":
        slow.say("Where do I live?", conversation=conversation)
    else:
        with pytest.raises(ForgottenError):
            slow.say("Where do I live?", conversation=conversation)

    assert places_holding("Paris", db) == set()
    assert chat.memory.current_facts("alice") == []
    events = chat.memory.events("alice", conversation)
    assert [(event.answered_by is None, event.extraction_failed) for event in events] == {
        "the message": [],
        "the reply": [(True, True)],
        "the facts": [(False, True)],
    }[moment]


def test_after_a_forget_a_turn_without_a_reply_stores_no_fact_and_no_thread(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    chat.use(replies=[""], others=[Meanwhile(lambda: forget(chat.memory))])

    given: Any = {"messages": [HumanMessage("I have a cat.")]}
    # Then LangGraph writes only once, at the very end.
    with pytest.raises(ForgottenError):
        chat.agent.invoke(given, chat.memory.config("alice", "second"), durability="exit")

    assert chat.memory.current_facts("alice") == []
    [asked] = chat.memory.events("alice", "second")
    assert asked.extraction_failed, "so that it can be tried again"
    assert [db[name].count_documents({}) for name in THREADS] == [0, 0]


def test_a_forget_between_recall_and_its_receipt_stops_the_turn_before_the_model(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    chat.use(lambda message, **_: [NewFact(f"Owns book {n}") for n in range(20)])
    chat.say("Here are twenty books.")  # So that recall searches, which is when this happens.
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    class Slow(Meanings):
        def embed_query(self, text: str) -> list[float]:
            forget(chat.memory)
            return super().embed_query(text)

    slow = Chat(Memory(db["memory"], Slow()))
    with pytest.raises(ForgottenError):
        slow.say("Where do I live?", conversation="second")

    assert slow.model.requests == []
    assert [event.receipt for event in chat.memory.events("alice", "second")] == [None]
    assert places_holding("Paris", db) == set()


def test_a_paused_turn_cannot_go_on_after_a_forget(chat: Chat, db: Database[Document]) -> None:
    chat.say("I live in Paris.")
    setup: Any = {"tools": [weather], "others": [ask_first()]}
    chat.use(replies=[AIMessage("Paris?", tool_calls=LOOK_UP.tool_calls)], **setup)
    chat.say("Is it raining?", conversation="paused")
    before = said(chat, "paused")
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    forget(chat.memory)

    assert places_holding("Paris", db) == set()
    chat.use(**setup)
    with pytest.raises(ValueError, match="something was forgotten"):
        approve(chat, "paused")
    assert chat.model.requests == []
    assert said(chat, "paused") == before
    chat.say("Bye", conversation="paused")
    assert request(chat) == ["Bye"]


def test_forgetting_a_user_leaves_nothing_of_them_and_touches_no_one_else(
    chat: Chat, db: Database[Document]
) -> None:
    for user in ("alice", 'alice", "first', "alic", "bob"):
        chat.say("I live in Paris.", user=user)
        chat.say("Hello", user=user, conversation="second")
    assert len(db["checkpoints"].distinct("thread_id")) == 8, "a new user clears only their own"
    of_alice = {"$regex": r'^\["alice", '}

    def of_others() -> list[Any]:
        kept = [list(db[name].find({"thread_id": {"$not": of_alice}})) for name in THREADS]
        return [*kept, list(db["memory"].find({"user": {"$ne": "alice"}, "kind": {"$ne": "user"}}))]

    before = of_others()
    assert all(before)
    forget(chat.memory)  # So that there is a marker too.
    chat.use()
    chat.say("I have a cat.")
    assert all(db[name].count_documents({"thread_id": of_alice}) for name in THREADS)

    chat.memory.forget_user("alice")

    assert of_others() == before
    assert not any(db[name].count_documents({"thread_id": of_alice}) for name in THREADS)
    assert (
        db["memory"].count_documents({"$or": [{"user": "alice"}, {"_id": {"user": "alice"}}]}) == 0
    )
    chat.say("Hello")
    assert request(chat) == ["Hello"]


def test_a_user_with_very_many_threads_can_be_forgotten(chat: Chat, db: Database[Document]) -> None:
    """Their ids do not fit in one answer of 16 MB, which is all that `distinct` can give."""
    turn_of(chat.memory)
    [key] = db["memory"].distinct("key")
    config = chat.memory.config("alice", "c" * 5000)
    thread = config["configurable"]["thread_id"].removesuffix('"]')
    db["checkpoints"].insert_many(
        [{"thread_id": f'{thread}{n}"]{key}', "checkpoint_id": "1"} for n in range(3400)]
    )

    chat.memory.forget_user("alice")

    assert db["checkpoints"].count_documents({}) == 0


@pytest.mark.parametrize("nth", [1, 2, 4], ids=["texts", "threads", "the mark"])
def test_who_comes_back_while_they_are_being_forgotten_loses_nothing_new(
    chat: Chat, db: Database[Document], nth: int
) -> None:
    """Not even a message with the id of an old one, which the slow call is about to delete."""
    chat.say(HumanMessage("I live in Paris.", id="home"))
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    comes_back = Before("delete", nth, lambda: chat.say(HumanMessage("I like Rome.", id="home")))

    slowed(db, comes_back).forget_user("alice")

    assert said(chat) == ["I like Rome.", "ok"]
    assert places_holding("Paris", db) == set()
    chat.say("Hello")
    assert request(chat)[-3:] == ["I like Rome.", "ok", "Hello"]


def test_a_turn_that_runs_when_its_user_is_forgotten_stores_nothing_more(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    turn = turn_of(chat.memory)
    refused = []

    def goes_on() -> None:
        with pytest.raises(ForgottenError):
            turn.remember(HumanMessage("LATE"))
        refused.append(True)

    slowed(db, Before("delete", 1, goes_on)).forget_user("alice")

    assert refused
    assert db["memory"].count_documents({}) == 0


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_forgetting_a_user_also_finishes_a_newer_call_that_was_killed(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    newer = Before("delete", 1, lambda: dies(db, lambda m: m.forget_user("alice"), "aggregate"))

    slowed(db, newer).forget_user("alice")

    assert db["memory"].count_documents({}) == 0
    assert places_holding("Paris", db) == set()


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_long_history_is_deleted_in_parts_that_stay_deleted(
    chat: Chat, db: Database[Document]
) -> None:
    """One transaction for all of it would take longer than MongoDB allows, each time again."""
    turn_of(chat.memory)
    db["memory"].insert_many([{"kind": "event", "user": "alice"} for _ in range(3500)])

    dies(db, lambda memory: memory.forget_user("alice"), "delete", nth=2)

    assert 0 < db["memory"].count_documents({"user": "alice"}) < 3500
    chat.memory.forget_user("alice")
    assert db["memory"].count_documents({}) == 0


def test_forgetting_one_fact_meanwhile_does_not_stop_the_deletion_of_the_user(
    chat: Chat, db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.say("I live in Paris.")
    chat.say("I have a cat.")
    monkeypatch.setattr("agent_with_memory.thread_keys.BATCH", 1)
    forgotten = []

    def act() -> None:
        assert 0 < len(said(chat)) < 4, "it should be between two batches"
        forget(chat.memory, "Has a cat")
        forgotten.append(True)

    slowed(db, Before("delete", 2, act)).forget_user("alice")

    assert forgotten
    assert db["memory"].count_documents({}) == 0
    assert [db[name].count_documents({}) for name in THREADS] == [0, 0]


# What the preview shows, and what a forget does with it


def test_the_preview_lists_all_that_goes_and_all_that_changes(chat: Chat) -> None:
    chat.use(lambda message, **_: [NewFact("Has a cat")])
    chat.say("I have a cat.", conversation="cat")
    cat = the_fact(chat.memory, "Has a cat")
    chat.use()
    chat.say("I live in Paris.")
    chat.say("I live in Oslo.")
    oslo = the_fact(chat.memory, "Lives in Oslo")
    found = [NewFact("Lives in Rome", (oslo.id,)), NewFact("Has a dog now", (cat.id,))]
    chat.use(lambda message, **_: found, ["Rome!"])
    chat.say("I moved to Rome and have a dog now.")
    chat.use(lambda message, **_: [NewFact("Lives in Rome")])
    chat.say("Did I say Rome?", conversation="second")

    rome = chat.memory.current_facts("alice")[-1]
    assert rome.text == "Lives in Rome"
    before = [chat.memory.current_facts("alice"), said(chat), said(chat, "second")]
    preview = chat.memory.preview("alice", rome.id)

    assert before == [chat.memory.current_facts("alice"), said(chat), said(chat, "second")]
    assert preview.fact == rome
    assert [fact.text for fact in preview.replaced] == ["Lives in Oslo", "Lives in Paris"]
    texts = ["I live in Paris.", "I live in Oslo.", "I moved to Rome and have a dog now."]
    assert [message.text for message in preview.messages] == texts
    assert [fact.text for fact in preview.others] == ["Has a dog now"]
    assert [fact.text for fact in preview.current_again] == ["Has a cat"]
    assert [fact.text for fact in preview.same_text] == ["Lives in Rome"]
    assert preview.same_text[0].id != rome.id
    # Neither is a fact that only is no longer current.
    assert chat.memory.preview("alice", preview.same_text[0].id).same_text == (rome,)
    assert preview.waiting == ()

    chat.memory.forget("alice", preview, keep=())

    assert [f.text for f in chat.memory.current_facts("alice")] == ["Lives in Rome", "Has a cat"]
    [again] = chat.memory.fact_history("alice", cat.id)
    assert again == cat, "as if it had never been replaced"


def test_the_same_text_is_only_looked_for_among_current_facts(chat: Chat) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    chat.use(lambda message, **_: [NewFact("Lives in Paris")])
    chat.say("Paris again.")

    preview = chat.memory.preview("alice", the_fact(chat.memory).id)

    assert preview.same_text == ()


def test_what_goes_itself_is_not_current_again(chat: Chat) -> None:
    chat.use(lambda message, **_: [NewFact("Lives in Paris"), NewFact("Has a cat")])
    chat.say("Paris, with a cat.")
    paris, cat = (the_fact(chat.memory, text) for text in ("Lives in Paris", "Has a cat"))
    found = [NewFact("Lives in Rome", (paris.id,)), NewFact("Has a dog now", (cat.id,))]
    chat.use(lambda message, **_: found)
    chat.say("Rome, with a dog.")

    preview = chat.memory.preview("alice", the_fact(chat.memory, "Lives in Rome").id)

    assert {fact.text for fact in preview.others} == {"Has a cat", "Has a dog now"}
    assert preview.current_again == ()


def test_the_preview_shows_every_message_that_a_reply_answered(chat: Chat) -> None:
    chat.say([HumanMessage("I live in Paris."), HumanMessage("Is it far?")])

    [one] = chat.memory.preview("alice", the_fact(chat.memory).id).replies

    assert [message.text for message in one.asked] == ["I live in Paris.", "Is it far?"]


class Counts(CommandListener):
    """Counts the commands that a client sends."""

    sent = 0

    def started(self, event: Any) -> None:
        self.sent += 1

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


def test_a_preview_takes_as_many_queries_for_a_long_history_as_for_a_short_one(
    chat: Chat, db: Database[Document]
) -> None:
    """One query for each conversation is too slow for a user who has thousands of them."""
    chat.say("I live in Paris.")
    paris = the_fact(chat.memory).id
    setup: Any = {"tools": [weather], "others": [ask_first()]}
    counts = Counts()
    memory = Memory(MongoClient[Document](MONGODB_URI, event_listeners=[counts])[db.name]["memory"])
    sent = []
    for conversations in (range(1), range(1, 6)):
        for n in conversations:
            pauses = [AIMessage("", tool_calls=LOOK_UP.tool_calls) for _ in range(2)]
            chat.use(replies=[pauses[0], "Rain.", pauses[1]], **setup)
            chat.say("Is it raining?", conversation=str(n))
            approve(chat, str(n))
            chat.say("And now?", conversation=str(n))
        before = counts.sent
        assert len(memory.preview("alice", paris).waiting) == conversations.stop
        sent.append(counts.sent - before)

    assert sent[0] == sent[1]


def test_forgetting_an_old_fact_leaves_the_one_that_replaced_it(chat: Chat) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat.memory)
    chat.say("I live in Rome.")

    chat.memory.forget("alice", chat.memory.preview("alice", paris.id), keep=())

    [rome] = chat.memory.current_facts("alice")
    assert rome.text == "Lives in Rome"
    assert chat.memory.fact_history("alice", rome.id) == [rome]
    assert said(chat) == ["I live in Rome."]


def test_a_restored_fact_does_not_go_with_the_one_that_had_replaced_it(chat: Chat) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat.memory)
    chat.say("I live in Rome.")
    chat.memory.restore("alice", paris.id)

    forget(chat.memory, "Lives in Rome")

    assert [fact.id for fact in chat.memory.current_facts("alice")] == [paris.id]


def test_the_preview_lists_every_reply_that_may_repeat_it_and_why(chat: Chat) -> None:
    chat.use(replies=[f"Reply {n}" for n in range(1, 9)])
    chat.say("Hello")
    chat.say("I live in Paris.")
    paris = the_fact(chat.memory)
    chat.say("Where should I eat?", conversation="told")
    chat.say("I live in Rome.", conversation="moved")
    chat.say("Where do I live?")
    chat.say("Is it far?", conversation="never told")
    chat.say("Why there?", conversation="told")

    preview = chat.memory.preview("alice", paris.id)

    assert [
        (one.reply.conversation, one.asked[0].text, one.reply.text, one.why)
        for one in preview.replies
    ] == [
        ("first", "I live in Paris.", "Reply 2", "answers"),
        ("told", "Where should I eat?", "Reply 3", "sent"),
        ("moved", "I live in Rome.", "Reply 4", "sent"),
        ("first", "Where do I live?", "Reply 5", "later"),
        ("told", "Why there?", "Reply 7", "later"),
    ]


def test_a_reply_between_two_messages_that_go_is_listed_too(chat: Chat) -> None:
    chat.use(lambda message, **_: [], ["Reply 1", "Reply 2"])
    chat.say("I live in Paris.")
    chat.say("Is it far?")  # Without the fact, which is found only later.
    [home, *_] = chat.memory.events("alice", "first")
    extract(chat, home.id, NewFact("Lives in Paris"))
    chat.use(replies=["Reply 3"])
    chat.say("I live in Rome.")

    preview = chat.memory.preview("alice", the_fact(chat.memory, "Lives in Rome").id)

    assert [(one.reply.text, one.why) for one in preview.replies] == [
        ("Reply 1", "answers"),
        ("Reply 3", "answers"),
        ("Reply 2", "later"),
    ]


def test_a_reply_is_listed_also_if_the_clock_of_its_server_was_behind(
    chat: Chat, db: Database[Document]
) -> None:
    home = HumanMessage("I live in Paris.")
    chat.fail(home)  # So no other reply is found first.
    extract(chat, str(home.id), NewFact("Lives in Paris"))
    chat.use(replies=["Try the bistro."])
    chat.say("Where should I eat?", conversation="second")
    [_, reply] = chat.memory.events("alice", "second")
    behind = {"$set": {"time": reply.time - timedelta(hours=1)}}
    db["memory"].update_one({"_id": reply.id}, behind)

    preview = chat.memory.preview("alice", the_fact(chat.memory).id)

    assert [(one.reply.text, one.why) for one in preview.replies] == [("Try the bistro.", "sent")]


def test_replies_stay_if_they_are_named_and_all_others_go(chat: Chat) -> None:
    chat.use(replies=["Paris is nice.", "Try the bistro.", "Sunny."])
    chat.say("I live in Paris.")
    chat.say("Where should I eat?", conversation="food")
    chat.say("Is it raining?", conversation="weather")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    nice, bistro, sunny = (one.reply for one in preview.replies)
    chat.use(replies=["A later one."])
    chat.say("Still raining?", conversation="weather")
    [*_, later] = chat.memory.events("alice", "weather")

    forgotten = chat.memory.forget("alice", preview, keep=[sunny.id])

    assert preview.fact
    assert forgotten.facts == (preview.fact.id,)
    assert forgotten.messages == (preview.fact.source,)
    assert sorted(forgotten.replies) == sorted([nice.id, bistro.id, later.id])
    assert forgotten.kept == (sunny.id,)
    assert (said(chat), said(chat, "food")) == ([], ["Where should I eat?"])
    asked, reply, again = chat.memory.events("alice", "weather")
    assert (reply, asked.answered_by) == (sunny, sunny.id)
    assert again.answered_by == later.id, "it was answered, so nobody should send it again"
    assert preview.fact
    assert asked.receipt and [seen.id for seen in asked.receipt.facts] == [preview.fact.id]
    chat.use()
    chat.say("Bye", conversation="weather")
    assert request(chat) == ["Is it raining?", "Sunny.", "Bye"]
    with pytest.raises(ValueError, match="reply was forgotten is answered already"):
        chat.say(HumanMessage(again.text, id=again.id), conversation="weather")


def test_all_replies_can_stay(chat: Chat, db: Database[Document]) -> None:
    chat.use(replies=["Paris is nice.", "Try the bistro."])
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    chat.say("Where should I eat?")

    forgotten = chat.memory.forget("alice", preview, keep="all")

    assert (len(forgotten.kept), forgotten.replies) == (2, ())
    assert said(chat) == ["Paris is nice.", "Where should I eat?", "Try the bistro."]
    assert places_holding("Paris", db) == {"memory.text"}, "only in the reply that was kept"


def test_only_replies_that_were_shown_can_be_kept(chat: Chat) -> None:
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    chat.say("Hello")
    [*_, unseen] = chat.memory.events("alice", "first")

    for keep in ([unseen.id], ["unknown"], "", preview.replies[0].reply.id):
        with pytest.raises(ValueError, match="`keep` must be"):
            chat.memory.forget("alice", preview, keep)

    assert the_fact(chat.memory) == preview.fact
    with pytest.raises(TypeError, match="keep"):
        chat.memory.forget("alice", preview)  # type: ignore[call-arg]


@pytest.mark.parametrize("more", ["a fact", "a message"])
def test_if_more_would_go_than_shown_nothing_does_and_the_error_has_a_new_preview(
    chat: Chat, more: str
) -> None:
    chat.use(replies=[LOOK_UP], tools=[weather], others=[ask_first()])
    chat.say("Is it raining?", conversation="paused")
    chat.use()
    chat.say("I have a cat.")
    cat = the_fact(chat.memory, "Has a cat")
    chat.say(HumanMessage("I live in Rome.", id="rome"))
    rome = the_fact(chat.memory, "Lives in Rome")
    preview = chat.memory.preview("alice", rome.id)
    if more == "a fact":
        found = [NewFact("Lives in Rome"), NewFact("Likes Rome")]
    else:
        found = [NewFact("Lives in Rome", replaces=(cat.id,))]
    extract(chat, "rome", *found)
    before = [chat.memory.current_facts("alice"), chat.memory.events("alice", "first")]

    with pytest.raises(PreviewChangedError, match="nothing was deleted") as refused:
        chat.memory.forget("alice", preview, keep="all")

    assert [chat.memory.current_facts("alice"), chat.memory.events("alice", "first")] == before
    new = refused.value.preview
    assert new == chat.memory.preview("alice", rome.id)
    assert new.waiting == ("paused",)
    assert [f.text for f in (*new.replaced, *new.others)] == [
        "Likes Rome" if more == "a fact" else "Has a cat"
    ]
    chat.memory.forget("alice", new, keep=())
    assert said(chat) == (["I have a cat.", "ok"] if more == "a fact" else [])


def test_only_a_users_own_fact_can_be_forgotten(chat: Chat) -> None:
    chat.say("I live in Paris.", user="bob")
    [bobs] = chat.memory.current_facts("bob")
    preview = chat.memory.preview("bob", bobs.id)

    with pytest.raises(ValueError, match="has no fact"):
        chat.memory.preview("alice", bobs.id)
    with pytest.raises(ValueError, match="has no fact"):
        chat.memory.forget("alice", preview, keep="all")

    assert chat.memory.current_facts("bob") == [bobs]
    chat.memory.forget("bob", preview, keep="all")
    with pytest.raises(ValueError, match="has no fact"):
        chat.memory.forget("bob", preview, keep="all")


def test_the_preview_names_the_conversations_that_wait_for_approval(chat: Chat) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat.memory)
    setup: Any = {"tools": [weather], "others": [ask_first()]}
    paused = '["paused"]'  # A thread id has such characters around the name.
    for conversation in ("approved", paused):
        chat.use(replies=[LOOK_UP, "Rain."], **setup)
        chat.say("Is it raining?", conversation=conversation)
    chat.use(replies=["Rain."], **setup)
    approve(chat, "approved")

    assert chat.memory.preview("alice", paris.id).waiting == (paused,)

    saver, chat.saver = chat.saver, None  # type: ignore[assignment]
    chat.use(replies=[LOOK_UP], **setup)
    graph = StateGraph(MessagesState).add_node("agent", chat.agent).add_edge(START, "agent")
    config = chat.memory.config("alice", "sub-graph")
    question = HumanMessage("Is it raining?")
    graph.compile(checkpointer=saver).invoke({"messages": [question]}, config)

    assert set(chat.memory.preview("alice", paris.id).waiting) == {paused, "sub-graph"}


def test_a_message_that_two_turns_answered_loses_both_replies(
    chat: Chat, db: Database[Document]
) -> None:
    home = HumanMessage("I live in Paris.")
    first = Chat(chat.memory, chat.saver)
    chat.use(replies=["Paris?"])
    first.use(replies=["Paris!"], others=[Meanwhile(lambda: chat.say(home))])
    first.say(home)
    [*_, one, other] = chat.memory.events("alice", "first")
    assert {one.text, other.text} == {"Paris?", "Paris!"}
    # The server that stored the replies may have a clock that is behind.
    earlier = {"$set": {"time": one.time - timedelta(hours=1)}}
    db["memory"].update_many({"role": "assistant"}, earlier)
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"

    forget(chat.memory)

    assert places_holding("Paris", db) == set()


# A forgotten message that comes back


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "its reply failed"])
def test_a_forgotten_message_that_is_sent_again_is_refused(
    chat: Chat, db: Database[Document], answered: bool
) -> None:
    home = HumanMessage("I live in Paris.")
    chat.say("Hello")
    if answered:
        chat.say(home)
    else:
        chat.fail(home)
        extract(chat, str(home.id), NewFact("Lives in Paris"))
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    forget(chat.memory)
    chat.use()

    for _ in range(2):
        with pytest.raises(ValueError, match="a message that was forgotten"):
            chat.say(home)

    assert chat.model.requests == []
    assert places_holding("Paris", db) == set()
    with pytest.raises(ValueError, match="already taken"):
        turn_of(chat.memory).remember(home)
    chat.say("Bye")
    assert request(chat) == ["Hello", "ok", "Bye"]


@pytest.mark.parametrize("as_dictionaries", [False, True], ids=["objects", "dictionaries"])
def test_a_caller_that_sends_the_whole_conversation_does_not_bring_it_back(
    chat: Chat, db: Database[Document], as_dictionaries: bool
) -> None:
    chat.use(replies=[AIMessage("ok", id="r1"), AIMessage("Paris is nice.", id="r2")])
    whole: list[Any] = [HumanMessage("Hello", id="m1"), AIMessage("ok", id="r1")]
    chat.say(whole[0])
    whole += [HumanMessage("I live in Paris.", id="m2"), AIMessage("Paris is nice.", id="r2")]
    chat.say(whole[2])
    if as_dictionaries:
        whole = [{"role": m.type, "content": m.text, "id": m.id} for m in whole]
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    forget(chat.memory)
    chat.use(replies=[AIMessage("ok", id="r3"), "ok"])

    whole.append(HumanMessage("And now?", id="m3"))
    chat.say(whole)
    assert request(chat) == ["Hello", "ok", "And now?"]
    whole += [AIMessage("ok", id="r3"), HumanMessage("Bye", id="m4")]
    chat.say(whole)

    assert request(chat) == ["Hello", "ok", "And now?", "ok", "Bye"]
    assert places_holding("Paris", db) == set()
    assert said(chat) == ["Hello", "ok", "And now?", "ok", "Bye", "ok"]


# A process that dies, and several at once


class Before(CommandListener):
    """Does something when a client is about to send a command for the nth time."""

    def __init__(self, command: str, nth: int, act: Callable[[], object]) -> None:
        self._command, self._left, self._act = command, nth, act

    def started(self, event: Any) -> None:
        if event.command_name == self._command:
            self._left -= 1
            if not self._left:
                self.session = event.command.get("lsid")
                # Another process would not be in this one's transaction either.
                contextvars.Context().run(self._act)

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


def slowed(db: Database[Document], before: Before) -> Memory:
    """A Memory of the same collection, with a client of its own."""
    return Memory(MongoClient[Document](MONGODB_URI, event_listeners=[before])[db.name]["memory"])


def dies(
    db: Database[Document], act: Callable[[Memory], object], command: str, nth: int = 1
) -> None:
    """Do something in another process, which is killed at that command.

    MongoDB would end its transaction after a minute. Here it is told to do so at once.
    """
    fork = multiprocessing.get_context("fork")
    session, sender = fork.Pipe(duplex=False)

    def kill() -> None:
        sender.send(before.session)
        os.kill(os.getpid(), signal.SIGKILL)

    before = Before(command, nth, kill)
    process = fork.Process(target=lambda: act(slowed(db, before)))
    process.start()
    process.join(30)
    assert process.exitcode == -signal.SIGKILL
    db.client.admin.command("killSessions", [session.recv()])


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
@pytest.mark.parametrize("then", ["a turn", "a forget"])
@pytest.mark.parametrize(
    ("command", "nth", "done"),
    [
        ("find", 1, False),
        ("commitTransaction", 1, False),
        ("aggregate", 1, True),
        ("delete", 3, True),
    ],
    ids=["before", "in the transaction", "after it", "while it clears the threads"],
)
def test_a_forget_that_is_killed_did_all_or_nothing_and_the_next_call_works(
    chat: Chat,
    db: Database[Document],
    command: str,
    nth: int,
    done: bool,
    then: str,
) -> None:
    chat.say("I have a cat.", conversation="cat")
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    # But for the count of writes, which does not matter.
    before = list(db["memory"].find({}, {"writes": 0}))

    dies(db, lambda memory: memory.forget("alice", preview, keep=()), command, nth)

    left = places_holding("Paris", db)
    if done:
        assert left and left.isdisjoint(IN_MEMORY), "the threads are what it had still to delete"
    else:
        assert list(db["memory"].find({}, {"writes": 0})) == before and left >= EVERYWHERE
    if then == "a turn":
        chat.say("Hello", conversation="second")
        assert ("Lives in Paris" in chat.model.last_request) != done
    else:
        forget(chat.memory, "Has a cat" if done else "Lives in Paris")
    if done or then == "a forget":
        assert places_holding("Paris", db) == set()


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
@pytest.mark.parametrize("then", ["the user comes back", "again", "an extraction"])
@pytest.mark.parametrize(
    ("command", "nth"),
    [("aggregate", 1), ("delete", 3)],
    ids=["before it deletes anything", "while it deletes the threads"],
)
def test_if_forgetting_a_user_is_killed_a_later_call_deletes_the_rest(
    chat: Chat, db: Database[Document], command: str, nth: int, then: str
) -> None:
    chat.say("I live in Paris.")
    home = chat.memory.events("alice", "first")[0].id

    dies(db, lambda memory: memory.forget_user("alice"), command, nth)

    left = places_holding("Paris", db) & IN_MEMORY
    assert left == (IN_MEMORY if command == "aggregate" else set())
    assert places_holding("Paris", db)
    assert db["memory"].distinct("_id", {"leaving": True}) == [{"user": "alice"}], "to find it by"
    if then == "the user comes back":
        dies(db, turn_of, "aggregate")  # Killed too.
        chat.say("Hello")
        assert request(chat) == ["Hello"]
        assert db["memory"].count_documents({"leaving": True}) == 0
    elif then == "an extraction":
        with pytest.raises(ValueError, match="no message"):
            extract(chat, home)
    else:
        chat.memory.forget_user("alice")
        assert db["memory"].count_documents({}) == 0
    assert places_holding("Paris", db) == set()


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_turn_that_is_killed_while_it_stores_a_reply_stores_none(
    chat: Chat, db: Database[Document]
) -> None:
    question = HumanMessage("Where do I live?")

    def turn(memory: Memory) -> None:
        dying = Chat(memory)
        dying.use(replies=["LOST"])
        dying.say(question)

    dies(db, turn, "commitTransaction", nth=3)  # After those of the message and its receipt.
    assert said(chat) == ["Where do I live?"]

    chat.say(question)
    assert said(chat) == ["Where do I live?", "ok"]


def test_a_call_that_waits_for_a_dead_process_ends_with_a_plain_error(
    chat: Chat, db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    monkeypatch.setattr("agent_with_memory.time_limits.PATIENCE", 0.5)
    began = time.monotonic()

    with db.client.start_session() as session, session.start_transaction():
        everything = {"$set": {"touched": True}}
        db["memory"].update_many({}, everything, session=session)
        with pytest.raises(TimeoutError, match="Try again in a minute"):
            chat.memory.forget("alice", preview, keep="all")
        with pytest.raises(TimeoutError, match="Try again in a minute"):
            chat.say("Hello")
        assert time.monotonic() - began < 5
        session.abort_transaction()

    chat.memory.forget("alice", preview, keep="all")
    chat.say("Hello")


def test_a_forget_that_takes_too_long_says_what_is_true(
    chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    monkeypatch.setattr("agent_with_memory.time_limits.LONGEST_FORGET", 1e-6)

    with pytest.raises(TimeoutError, match=r"all of it or nothing.* keep"):
        chat.memory.forget("alice", preview, keep="all")

    assert the_fact(chat.memory) == preview.fact


def test_a_forget_that_cannot_delete_the_old_threads_has_happened_all_the_same(
    chat: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    lost = Before("aggregate", 1, lambda: client.close())
    client = MongoClient[Document](MONGODB_URI, event_listeners=[lost])

    forgotten = Memory(client[db.name]["memory"]).forget("alice", preview, keep=())

    assert preview.fact
    assert forgotten.facts == (preview.fact.id,)
    [warning] = caplog.records
    assert "next turn" in warning.message
    left = places_holding("Paris", db)
    assert left and left.isdisjoint(IN_MEMORY)
    chat.say("Hello")
    assert places_holding("Paris", db) == set()


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_slow_forget_leaves_the_mark_of_a_newer_one_that_was_killed(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    chat.say("I have a cat.", conversation="second")

    def act() -> None:
        chat.say("Do I have a cat?", conversation="third")
        cat = chat.memory.preview("alice", the_fact(chat.memory, "Has a cat").id)
        dies(db, lambda memory: memory.forget("alice", cat, keep=()), "aggregate")

    # The first delete is that of the facts, and then come the threads.
    forget(slowed(db, Before("delete", 3, act)))

    assert {name for name in THREADS for place in places_holding("cat", db) if name in place}
    chat.say("Hello")
    assert {
        name for name in THREADS for place in places_holding("cat", db) if name in place
    } == set()


def test_what_is_said_during_a_forget_waits_for_it(chat: Chat, db: Database[Document]) -> None:
    """Otherwise a forget that takes long would begin again with every message, and never end."""
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    writes: list[Future[dict[str, Any]]] = []
    done_meanwhile: list[int] = []

    def act() -> None:
        writes.append(another.submit(chat.say, "Hello"))
        done_meanwhile.append(len(wait(writes, timeout=0.3).done))

    with ThreadPoolExecutor() as another:
        slowed(db, Before("find", 1, act)).forget("alice", preview, keep=())

    assert done_meanwhile == [0]
    assert isinstance(writes[0].exception(), ForgottenError)
    chat.say("Hello again")
    assert request(chat) == ["Hello again"]


def test_a_forget_cannot_come_between_the_check_and_the_commit_of_a_reply(
    chat: Chat, db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise the reply would be stored and the forget would not have seen it."""
    chat.say("I live in Paris.")
    refused: list[BaseException | None] = []

    def act() -> None:
        with monkeypatch.context() as patch, ThreadPoolExecutor() as another:
            patch.setattr("agent_with_memory.time_limits.PATIENCE", 0.3)
            refused.append(another.submit(forget, chat.memory).exception())

    # The first two transactions stored the message and its receipt.
    slow = Chat(slowed(db, Before("commitTransaction", 3, act)))
    slow.use(replies=["You live in Paris."])
    slow.say("Where do I live?")

    assert [type(error) for error in refused] == [TimeoutError]
    assert said(chat)[-1] == "You live in Paris."
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    forget(chat.memory)
    assert places_holding("Paris", db) == set()


def test_a_slow_forget_does_not_delete_a_thread_that_began_after_a_newer_one(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    chat.say("I have a cat.", conversation="second")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)

    def act() -> None:
        forget(chat.memory, "Has a cat")
        chat.say("Hello", conversation="third")

    # When it looks for the threads to delete.
    slowed(db, Before("aggregate", 1, act)).forget("alice", preview, keep=())

    config = chat.memory.config("alice", "third")
    assert [m.text for m in chat.agent.get_state(config).values["messages"]] == ["Hello", "ok"]


def test_a_forget_just_as_a_run_begins_does_not_let_the_text_in(
    chat: Chat, db: Database[Document]
) -> None:
    home, reply = HumanMessage("I live in Paris.", id="m1"), AIMessage("Paris!", id="r1")
    chat.use(replies=[reply])
    chat.say(home)
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    # A run first reads the user's key, and then what they have forgotten.
    slow = Chat(slowed(db, Before("find", 2, lambda: forget(chat.memory))))

    with pytest.raises(ForgottenError):
        slow.say([home, reply, HumanMessage("And now?")])

    assert places_holding("Paris", db) == set()


def test_two_forgets_and_two_finishers_at_once_do_not_get_in_each_others_way(
    chat: Chat, db: Database[Document]
) -> None:
    for round in range(3):
        chat.use()
        chat.say("I live in Paris.")
        chat.say("I have a cat.", conversation="second")
        previews = [
            chat.memory.preview("alice", fact.id) for fact in chat.memory.current_facts("alice")
        ]
        assert places_holding("Paris", db) and places_holding("cat", db), "the scan is blind"

        with ThreadPoolExecutor() as pool:
            forgets = [pool.submit(chat.memory.forget, "alice", p, ()) for p in previews]
            # This clears what a forget has left, if it comes in between.
            finishers = [pool.submit(turn_of, chat.memory) for _ in range(2)]
            assert all(forget.result() for forget in forgets)
            assert all(finisher.result() for finisher in finishers)

        assert places_holding("Paris", db) == places_holding("cat", db) == set(), round
        chat.say("Hello")
        assert request(chat) == ["Hello"]
        chat.memory.forget_user("alice")


class Limits(CommandListener):
    """Keeps the time limit of each delete of checkpoints, None for none."""

    def __init__(self) -> None:
        self.of_deletes: list[int | None] = []

    def started(self, event: Any) -> None:
        if event.command.get("delete") == "checkpoints":
            self.of_deletes.append(event.command.get("maxTimeMS"))

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


@pytest.mark.parametrize("whole", [False, True], ids=["forget", "forget_user"])
def test_old_threads_are_deleted_by_a_second_try_if_the_first_is_cut_off(
    chat: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture, whole: bool
) -> None:
    chat.say("I live in Paris.")
    preview = chat.memory.preview("alice", the_fact(chat.memory).id)
    assert places_holding("Paris", db) >= EVERYWHERE, "the scan is blind"
    limits = Limits()

    with Proxy() as proxy, MongoClient[Document](proxy.uri, event_listeners=[limits]) as client:
        memory = Memory(client[db.name]["memory"])
        # The delete of checkpoints, as BSON writes it.
        proxy.fail(b"delete\x00\x0c\x00\x00\x00checkpoints\x00", cut=True, once=True)
        memory.forget_user("alice") if whole else memory.forget("alice", preview, keep=())

    assert proxy.failed == 1
    assert places_holding("Paris", db) == set()
    assert caplog.records == []
    first, second = limits.of_deletes
    assert first is None
    assert second and second <= 50_000, "a lost MongoDB would hold the caller twice"

"""The saver of a Memory: which one a turn needs, and that it stores what a MongoDBSaver stores."""

from collections.abc import Callable
from typing import Any

import pytest
from conftest import LOOK_UP, Chat, Document, ScriptedModel, ask_first, weather
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command
from pymongo.database import Database
from raw_scan import places_holding

from agent_with_memory import Memory

type Savers = Callable[[Database[Document]], Any]


@pytest.mark.parametrize(
    "saver",
    [
        lambda db: MongoDBSaver(db.client, db.name),
        lambda db: InMemorySaver(),
        lambda db: None,
        lambda db: Memory(db["another"]).saver(),
    ],
    ids=["MongoDBSaver", "InMemorySaver", "none", "that of another Memory"],
)
def test_a_turn_without_the_saver_of_its_memory_is_refused(
    chat: Chat, db: Database[Document], saver: Savers
) -> None:
    chat.saver = saver(db)
    chat.use()

    with pytest.raises(ValueError, match=r"checkpointer=memory\.saver\(\)"):
        chat.say("I live in Paris.")

    assert chat.model.requests == [] and chat.memory.events("alice", "first") == []


def calls(chat: Chat, saver: Any) -> Any:
    """A graph that calls the agent from a node, for a conversation of its own."""

    def node(state: MessagesState) -> MessagesState:
        chat.say("I live in Paris.", user="bob", conversation="inner")
        return state

    graph = StateGraph(MessagesState).add_node("node", node).add_edge(START, "node")
    return graph.compile(checkpointer=saver)


def test_an_agent_that_another_graph_calls_needs_the_saver_too(chat: Chat) -> None:
    outer = calls(chat, chat.saver)
    config = chat.memory.config("alice", "outer")
    outer.invoke({"messages": [HumanMessage("Hello")]}, config)
    assert [event.text for event in chat.memory.events("bob", "inner")] == [
        "I live in Paris.",
        "ok",
    ]

    chat.saver = None  # type: ignore[assignment]
    chat.use()
    with pytest.raises(ValueError, match=r"checkpointer=memory\.saver\(\)"):
        outer.invoke({"messages": [HumanMessage("Hello")]}, config)

    assert chat.model.requests == []


def asks(helper: Chat, user: str, *, with_its_own_config: bool) -> BaseTool:
    """A tool that asks another agent something, for this user in the conversation "desk"."""

    @tool
    def ask(config: RunnableConfig) -> str:
        """Ask the helper."""
        given = helper.memory.config(user, "desk")
        if with_its_own_config:
            settings = {**config["configurable"], **given["configurable"]}
            given = {**config, "configurable": settings}
        helper.agent.invoke({"messages": [HumanMessage("A question")]}, given)
        return "asked"

    return ask


ASK = AIMessage("", tool_calls=[{"name": "ask", "args": {}, "id": "1"}])


@pytest.mark.parametrize("with_its_own_config", [True, False])
@pytest.mark.parametrize("user", ["bob", "alice"])
def test_an_agent_that_a_tool_calls_has_a_turn_of_its_own(
    chat: Chat, user: str, with_its_own_config: bool
) -> None:
    """LangGraph's config holds the caller's `Run`, and the tool may hand that on."""
    chat.say("I live in Paris.", conversation="home")
    helper = Chat(chat.memory)
    helper.say("I have a cat.", "bob", "home")
    chat.use(
        replies=[ASK, "done"], tools=[asks(helper, user, with_its_own_config=with_its_own_config)]
    )

    chat.say("Go")

    assert [e.text for e in chat.memory.events(user, "desk")] == ["A question", "ok"]
    assert [e.text for e in chat.memory.events("alice", "first")] == ["Go", "done"]
    sent = [text in helper.model.last_request for text in ("Lives in Paris", "Has a cat")]
    assert sent == [user == "alice", user == "bob"]


def test_an_agent_with_another_memory_needs_a_config_of_its_own(
    chat: Chat, db: Database[Document]
) -> None:
    helper = Chat(Memory(db["another"]))
    chat.use(replies=[ASK], tools=[asks(helper, "bob", with_its_own_config=True)])
    with pytest.raises(ValueError, match="takes the saver from the config of the caller"):
        chat.say("Go")
    assert helper.model.requests == [] and helper.memory.events("bob", "desk") == []

    chat.use(replies=[ASK, "done"], tools=[asks(helper, "bob", with_its_own_config=False)])
    chat.say("Go", conversation="second")

    assert [event.text for event in helper.memory.events("bob", "desk")] == ["A question", "ok"]


def test_a_time_to_live_is_passed_through(db: Database[Document]) -> None:
    other = db.client[f"{db.name}_ttl"]
    try:
        memory = Memory(other["memory"])
        chat = Chat(memory, memory.saver(ttl=3600))
        chat.say("Hello")

        for name in ("checkpoints", "checkpoint_writes"):
            assert other[name].count_documents({}) == other[name].count_documents(
                {"created_at": {"$exists": True}}
            )
            expiries = [i.get("expireAfterSeconds") for i in other[name].list_indexes()]
            assert 3600 in expiries
    finally:
        db.client.drop_database(other.name)


def stored(saver: MongoDBSaver) -> list[Any]:
    """Every checkpoint as it is stored, without the ids and times that differ from run to run."""

    def plain(value: Any) -> Any:
        if isinstance(value, list):
            return [plain(inner) for inner in value]
        if isinstance(value, dict):
            return {key: plain(inner) for key, inner in value.items()}
        return (value.type, value.text) if hasattr(value, "text") else type(value).__name__

    return [
        (
            found.config["configurable"]["thread_id"],
            found.config["configurable"]["checkpoint_ns"],
            found.metadata,
            plain(found.checkpoint["channel_values"]),
            sorted((write[1], str(plain(write[2]))) for write in found.pending_writes or []),
            found.parent_config is None,
        )
        for found in saver.list(None)
    ]


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
def test_without_a_forget_it_stores_what_a_mongodbsaver_stores(
    chat: Chat, db: Database[Document], durability: Any
) -> None:
    config = chat.memory.config("alice", "first")
    call = LOOK_UP.tool_calls[0]
    twice = AIMessage("", tool_calls=[call, {**call, "id": "2"}])
    collections = [db["checkpoints"], db["checkpoint_writes"]]
    kept, counts = [], []
    for saver in (MongoDBSaver(db.client, db.name), chat.saver):
        for collection in collections:
            collection.delete_many({})
        model = ScriptedModel(messages=iter(["Hi.", twice, twice, "Rain."]))
        agent = create_agent(model, [weather], middleware=[ask_first()], checkpointer=saver)
        for text in ("Hello", "Is it raining?"):
            agent.invoke({"messages": [HumanMessage(text)]}, config, durability=durability)
        decisions = {"decisions": [{"type": "approve"}] * 2}
        for _ in range(2):
            agent.invoke(Command(resume=decisions), config, durability=durability)
        assert model.requests[-1][-1].text == "TOOL RESULT"
        kept.append(stored(saver))
        counts.append([collection.count_documents({}) for collection in collections])

    assert len(kept[0]) >= 4
    assert kept[0] == kept[1] and counts[0] == counts[1]


@pytest.mark.parametrize("late", ["checkpoint", "writes"])
def test_what_langgraph_writes_after_a_forget_is_taken_back(
    chat: Chat, db: Database[Document], late: str
) -> None:
    """Each kind of write alone, because LangGraph may write either of them last."""
    chat.say("I live in Paris.")
    config = chat.memory.config("alice", "first")
    config["configurable"]["checkpoint_ns"] = ""
    found = chat.saver.get_tuple(config)  # As a run begins.
    assert found

    def write() -> None:
        if late == "checkpoint":
            versions = found.checkpoint["channel_versions"]
            chat.saver.put(config, found.checkpoint, found.metadata, versions)
        else:
            named = {**config["configurable"], "checkpoint_id": found.checkpoint["id"]}
            chat.saver.put_writes({"configurable": named}, [("said", "Paris")], "a task")

    for name in ("checkpoints", "checkpoint_writes"):
        db[name].delete_many({})
    write()
    assert places_holding("Paris", db) - {"memory.text", "memory.statement"}, "the scan is blind"
    chat.memory.forget_user("alice")

    write()

    assert places_holding("Paris", db) == set()


def test_callers_see_their_own_thread_ids_and_can_use_the_state_methods(chat: Chat) -> None:
    config = chat.memory.config("alice", "first")
    chat.say("Hello")
    chat.agent.get_state(config)  # The key of now stays in this config, which is used again.
    chat.memory.forget_user("alice")

    chat.agent.invoke({"messages": [HumanMessage("Hi")]}, config)
    edited = chat.agent.update_state(config, {"messages": [AIMessage("edited")]})

    history = list(chat.agent.get_state_history(config))
    assert [message.text for message in history[0].values["messages"]] == ["Hi", "ok", "edited"]
    thread = config["configurable"]["thread_id"]
    assert edited["configurable"]["thread_id"] == thread
    for snapshot in history:
        for found in (snapshot.config, snapshot.parent_config):
            assert found is None or found["configurable"]["thread_id"] == thread
    earlier = next(s for s in history if len(s.values.get("messages", [])) == 2)
    assert len(chat.agent.get_state(earlier.config).values["messages"]) == 2
    chat.saver.delete_thread(thread)
    assert chat.agent.get_state(config).values == {}


def test_what_a_mongodbsaver_has_stored_is_not_read_and_goes_with_the_first_forget(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    plain = create_agent(
        ScriptedModel(messages=iter([LOOK_UP])),
        [weather],
        middleware=[ask_first()],
        checkpointer=MongoDBSaver(db.client, db.name),
    )
    old = HumanMessage("An old thread")
    plain.invoke({"messages": [old]}, chat.memory.config("alice", "old"))
    assert places_holding("An old thread", db), "the scan is blind"

    chat.say("Hello", conversation="old")
    assert "An old thread" not in chat.model.last_request
    [paris] = chat.memory.current_facts("alice")
    preview = chat.memory.preview("alice", paris.id)
    chat.memory.forget("alice", preview, keep="all")

    assert preview.waiting == ()
    assert places_holding("An old thread", db) == set()

"""Claude checks that nothing before its thinking has changed. Memory changes things on purpose.

Each request is checked as `langchain-anthropic` would send it. The rules are Anthropic's:
https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
"""

import asyncio
import itertools
import os
import signal
import threading
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any

import pytest
from conftest import (
    LOOK_UP,
    Chat,
    Document,
    Nudge,
    ScriptedModel,
    ToolThenReply,
    approve,
    ask_first,
    extract,
    scripted_extractor,
    turn_of,
    wait_for_search,
    weather,
)
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    SummarizationMiddleware,
)
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command, Send
from pydantic import SecretStr
from pymongo.database import Database
from test_two_messages_at_once import in_another_process

from agent_with_memory import Memory, NewFact, UserMemoryMiddleware

THINKING = ("thinking", "redacted_thinking")

type Payload = dict[str, Any]


class Claude(AgentMiddleware[Any, Any, Any]):
    """Stands last, and keeps what `langchain-anthropic` would send for each request."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[Payload] = []
        self.signatures: dict[str, int] = {}  # Which request each thinking block answered.
        self.rows: dict[str, set[str]] = {}  # The blocks that came with each, none between them.

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        self._keep(request)
        return self._note(handler(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        self._keep(request)
        return self._note(await handler(request))

    def _keep(self, request: ModelRequest[Any]) -> None:
        model = ChatAnthropic(
            model_name="claude-sonnet-5-6", api_key=SecretStr("test"), timeout=None, stop=None
        )
        bound: Any = model.bind_tools(request.tools) if request.tools else model
        system = [request.system_message] if request.system_message else []
        kwargs = bound.kwargs if request.tools else {}
        self.sent.append(model._get_request_payload([*system, *request.messages], **kwargs))

    def _note(self, response: ModelResponse[Any]) -> ModelResponse[Any]:
        for message in response.result:
            row: set[str] = set()
            for block in message.content_blocks:
                if signature := _signature(block):
                    self.signatures[signature] = len(self.sent) - 1
                    self.rows[signature] = row
                    row.add(signature)
                else:
                    row = set()
        return response

    def check(self) -> int:
        """Every thinking block that was sent back stands after what it was produced after.

        Returns how many there were, because a request without thinking proves nothing.
        """
        checked = 0
        for payload in self.sent:
            messages = payload["messages"]
            for place, message in enumerate(messages):
                for index, block in enumerate(_blocks(message)):
                    if block["type"] not in THINKING:
                        continue
                    produced = self.sent[self.signatures[_signature(block)]]
                    assert payload.get("system") == produced.get("system")
                    assert payload.get("tools") == produced.get("tools")
                    assert messages[:place] == produced["messages"], "changed before thinking"
                    assert all(b["type"] in THINKING for b in _blocks(message)[:index])
                    assert self.rows[_signature(block)] <= {*thinking(payload)}, (
                        "one of a row is gone"
                    )
                    checked += 1
        return checked


def _blocks(message: Payload) -> list[Payload]:
    return message["content"] if isinstance(message["content"], list) else []


def _signature(block: Any) -> str:
    """What tells one thinking block from another, under each of its names."""
    if block.get("type") == "non_standard":
        block = block["value"]
    return str(
        block.get("signature") or block.get("extras", {}).get("signature") or block.get("data", "")
    )


def thinking(payload: Payload) -> list[str]:
    """The signatures of the thinking blocks in a request, in their order."""
    return [
        _signature(block)
        for message in payload["messages"]
        for block in _blocks(message)
        if block["type"] in THINKING
    ]


def thinks(text: str, signature: str, *, tool: str = "") -> AIMessage:
    """A reply of a model that thinks first. With `tool` it calls that tool."""
    return AIMessage(
        [
            {"type": "thinking", "thinking": "", "signature": signature},
            {"type": "text", "text": text},
        ],
        tool_calls=[{"name": tool, "args": {}, "id": f"call-{signature}"}] if tool else [],
        response_metadata={"model_provider": "anthropic"},
    )


def claude_chat(chat: Chat, replies: Sequence[AIMessage | str], **options: Any) -> Claude:
    claude = Claude()
    others = [*options.pop("others", []), claude]
    chat.use(replies=replies, tools=[weather], others=others, **options)
    return claude


def test_no_thinking_of_an_earlier_turn_is_sent(chat: Chat) -> None:
    claude = claude_chat(chat, [thinks("Noted.", "one"), thinks("Noted.", "two"), "Sure."])

    chat.say("I live in Paris.")
    chat.say("I live in Rome.")  # Other facts are recalled now, so the first turn has changed.
    chat.say("Where am I?")

    assert [thinking(payload) for payload in claude.sent] == [[], [], []]
    assert claude.check() == 0
    assert "Noted." in str(claude.sent[-1]["messages"])


ANTHROPIC = {"model_provider": "anthropic"}
V1 = {**ANTHROPIC, "output_version": "v1"}
REDACTED = {"type": "redacted_thinking", "data": "SIGNED"}
REASONING = {"type": "reasoning", "extras": {"signature": "SIGNED"}}


@pytest.mark.parametrize(
    "block, metadata",
    [
        ({"type": "thinking", "thinking": "", "signature": "SIGNED"}, {}),
        ({"type": "thinking", "thinking": "In short.", "signature": "SIGNED"}, ANTHROPIC),
        (REDACTED, ANTHROPIC),
        (REASONING, ANTHROPIC),
        (REASONING, V1),
        ({"type": "non_standard", "value": REDACTED}, V1),
    ],
)
@pytest.mark.parametrize("answer", [[{"type": "text", "text": "Hi."}], []])
def test_every_kind_of_thinking_leaves_earlier_turns(
    chat: Chat, block: dict[str, Any], metadata: dict[str, str], answer: list[Any]
) -> None:
    claude = claude_chat(chat, ["ok"])
    earlier = AIMessage([block, *answer], response_metadata=metadata)

    chat.say([HumanMessage("Hello"), earlier, HumanMessage("Go on.")])

    [payload], [request] = claude.sent, chat.model.requests
    assert all(message.content for message in request), "an empty message"
    assert "SIGNED" not in str(payload)
    assert all(message["content"] for message in payload["messages"]), "an empty message"
    assert ("Hi." in str(payload)) == bool(answer)


def test_reasoning_of_another_provider_is_left_in_the_request(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    theirs = {"type": "reasoning", "id": "rs_1", "summary": []}
    earlier = AIMessage([theirs], response_metadata={"model_provider": "openai"})

    chat.say([HumanMessage("Hello"), earlier, HumanMessage("Go on.")])

    assert [theirs] in [message.content for message in chat.model.requests[0]]


def test_a_turn_keeps_its_thinking_and_only_adds_to_its_request(chat: Chat) -> None:
    claude = claude_chat(
        chat,
        [
            thinks("Noted.", "old"),
            thinks("Let me look.", "one", tool="weather"),
            thinks("And again.", "two", tool="weather"),
            thinks("Rain.", "three"),
        ],
        others=[Nudge()],
    )

    chat.say("I live in Paris.")
    chat.say("Will it rain?")

    turn = claude.sent[1:]
    assert [thinking(payload) for payload in turn] == [[], ["one"], ["one", "two"]]
    assert claude.check() == 3
    for before, after in itertools.pairwise(turn):
        assert after["messages"][: len(before["messages"])] == before["messages"]
    assert turn[-1]["messages"][2]["content"][0]["text"].startswith("<memory>")


async def test_requests_are_the_same_through_ainvoke(chat: Chat) -> None:
    calls = thinks("Let me look.", "one", tool="weather")
    claude = claude_chat(chat, [thinks("Noted.", "old"), calls, "Rain."], others=[ask_first()])
    config = chat.memory.config("alice", "first")

    for given in ("I live in Paris.", "Will it rain?"):
        await chat.agent.ainvoke({"messages": [HumanMessage(given)]}, config)
    await chat.agent.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), config)

    assert [thinking(payload) for payload in claude.sent] == [[], [], ["one"]]
    assert claude.check() == 1
    assert "Lives in Paris" in str(claude.sent[-1]["messages"])


def test_the_system_prompt_and_tools_are_the_same_in_every_request(chat: Chat) -> None:
    claude = claude_chat(
        chat,
        ["ok", thinks("Let me look.", "one", tool="weather"), "Rain.", "ok"],
        system_prompt="Be kind.",
    )

    chat.say("I live in Paris.")
    chat.say("Will it rain?")
    chat.say("I live in Rome.")

    assert "Lives in Paris" in str(claude.sent[1]["messages"])
    assert claude.sent[0]["system"] == "Be kind."
    assert [tool["name"] for tool in claude.sent[0]["tools"]] == ["weather"]
    assert all(payload["system"] == claude.sent[0]["system"] for payload in claude.sent)
    assert all(payload["tools"] == claude.sent[0]["tools"] for payload in claude.sent)


def looked_up(turn: int) -> list[AnyMessage]:
    """A finished turn that used a tool: four messages."""
    call = {"name": "weather", "args": {}, "id": f"old-{turn}"}
    return [
        HumanMessage(f"Question {turn}", id=f"q{turn}"),
        AIMessage("", tool_calls=[call], id=f"c{turn}"),
        ToolMessage("Rain", tool_call_id=call["id"], id=f"t{turn}"),
        AIMessage(f"Answer {turn}", id=f"a{turn}"),
    ]


def test_the_history_is_cut_at_40_messages_and_the_turn_is_whole(chat: Chat) -> None:
    looks = [thinks("Let me look.", str(n), tool="weather") for n in range(22)]
    claude = claude_chat(chat, [*looks, "Done."])
    # 46 messages. The 40th from the end is a tool's result, whose call would be cut off.
    history = [message for turn in range(11) for message in looked_up(turn)]
    history += [HumanMessage("Thanks", id="thanks"), AIMessage("Welcome.", id="welcome")]

    chat.say([*history, HumanMessage("Look 22 times.", id="now")])

    for request in chat.model.requests:
        ids = [message.id for message in request]
        now = ids.index("now")
        assert ids[:now] == [message.id for message in history[8:]]  # From a question on.
    assert len(chat.model.requests[-1]) - now == 45  # The question, 22 calls and 22 results.
    assert claude.check() == sum(range(23))


def test_a_last_turn_longer_than_40_messages_leaves_its_question_and_reply(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    history: list[AnyMessage] = [HumanMessage("Hello", id="hello")]
    history += [AIMessage("Hi.", id=f"{n}") for n in range(40)]

    chat.say([*history, HumanMessage("Go on.", id="now")])

    assert [message.id for message in chat.model.requests[0]] == ["hello", "39", "now"]


def test_40_messages_of_history_are_all_sent(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    history = [message for turn in range(10) for message in looked_up(turn)]

    chat.say([*history, HumanMessage("Go on.", id="now")])

    assert len(chat.model.requests[0]) == 41


def test_a_system_message_of_the_thread_stays_when_the_history_is_cut(chat: Chat) -> None:
    claude = claude_chat(chat, ["ok"])
    history = [message for turn in range(15) for message in looked_up(turn)]

    chat.say([SystemMessage("Be kind."), *history, HumanMessage("Go on.", id="now")])

    assert claude.sent[0]["system"] == "Be kind."


def summarizes(*, at: int, keep: int) -> SummarizationMiddleware[Any, Any]:
    """Puts a summary in place of all but `keep` messages, once the thread holds `at`."""
    model = ScriptedModel(messages=iter(["THEY TALKED ABOUT RAIN"] * 9))
    return SummarizationMiddleware(model, trigger=("messages", at), keep=("messages", keep))


def test_a_summary_stays_when_the_history_is_cut(chat: Chat) -> None:
    claude_chat(chat, ["ok"], others=[summarizes(at=60, keep=50)])
    history = [message for turn in range(15) for message in looked_up(turn)]

    chat.say([*history, HumanMessage("Go on.", id="now")])

    [request] = chat.model.requests
    assert "THEY TALKED ABOUT RAIN" in request[0].text
    assert isinstance(request[1], HumanMessage), "the rest begins with a question"
    assert len(request) <= 41  # 40 of history, and the current message.
    assert request[-2].id == "a14"


# With 4 the question of the turn stays, with 2 it goes into the summary too. In a conversation's
# first turn there is no history that could show it. The last one is summarized twice.
@pytest.mark.parametrize(
    "earlier, at, keep, looks, later",
    [(2, 7, 4, 1, []), (2, 7, 2, 2, ["1"]), (0, 4, 2, 2, []), (2, 7, 2, 3, [])],
)
def test_after_a_summary_only_the_thinking_that_came_later_is_sent(
    chat: Chat, earlier: int, at: int, keep: int, looks: int, later: list[str]
) -> None:
    calls = [thinks("Let me look.", str(n), tool="weather") for n in range(looks)]
    replies: list[AIMessage | str] = [*["Hi."] * (earlier + 1), *calls, "Rain."]
    claude = claude_chat(chat, replies, others=[summarizes(at=at, keep=keep)])
    chat.say("I live in Paris.", conversation="before")

    for n in range(earlier):
        chat.say(f"Hello {n}")
    chat.say("Will it rain?")

    assert "THEY TALKED ABOUT RAIN" in str(claude.sent[-1]["messages"])
    assert thinking(claude.sent[-1]) == later
    claude.check()
    assert ("<memory>" in str(claude.sent[-1]["messages"])) == (keep == 4)


def waits_twice(chat: Chat, meanwhile: Callable[[], object], looks: int = 2) -> Claude:
    """A turn that thinks, waits for approval, calls a tool again and waits again.

    `meanwhile` runs during the first wait. The fact that the turn recalled is "Lives in Paris".
    """
    calls = [thinks("Let me look.", str(n), tool="weather") for n in range(looks)]
    claude = claude_chat(chat, ["ok", *calls, "Rain."], others=[ask_first()])
    chat.say(HumanMessage("I live in Paris.", id="home"), conversation="earlier")
    chat.say("Will it rain?")
    meanwhile()
    for _ in range(looks):
        approve(chat, "first")
    return claude


def test_a_turn_that_resumes_sends_the_same_block_and_thinking(chat: Chat) -> None:
    # The turns elsewhere take replies of the same model, so they get their own agent.
    other = Chat(chat.memory)

    def meanwhile() -> None:
        other.say("I live in Rome.", conversation="elsewhere")

    claude = waits_twice(chat, meanwhile)

    turn = claude.sent[1:]
    assert [thinking(payload) for payload in turn] == [[], ["0"], ["0", "1"]]
    assert claude.check() == 3
    for before, after in itertools.pairwise(turn):
        assert after["messages"][: len(before["messages"])] == before["messages"]
    assert "Lives in Paris" in str(turn[-1]["messages"])
    assert "Lives in Rome" not in str(turn[-1]["messages"])


def test_a_turn_that_resumes_without_a_fact_of_its_block_drops_its_thinking(chat: Chat) -> None:
    def meanwhile() -> None:
        extract(chat, "home")  # Finds nothing this time, so the fact is gone.

    claude = waits_twice(chat, meanwhile, looks=3)

    assert [thinking(payload) for payload in claude.sent[1:]] == [[], [], ["1"], ["1", "2"]]
    assert claude.check() == 3
    assert "Lives in Paris" not in str(claude.sent[-1]["messages"])


def test_a_fact_saved_while_a_turn_runs_does_not_change_its_later_requests(chat: Chat) -> None:
    other = Chat(chat.memory)

    @tool
    def move() -> str:
        """Move to Rome, as the user says in another conversation."""
        other.say("I live in Rome.", conversation="elsewhere")
        return "Moved."

    claude = Claude()
    calls = thinks("On my way.", "one", tool="move")
    chat.use(replies=["ok", calls, "Done.", "ok"], tools=[move], others=[claude])
    chat.say("I live in Paris.")

    chat.say("Move me.")

    assert [memory.text for memory in chat.memory.current_facts("alice")] == ["Lives in Rome"]
    assert claude.check() == 1
    assert "Lives in Rome" not in str(claude.sent[-1]["messages"])


MODES: list[Any] = ["values", "updates", "checkpoints", "tasks", "debug", "messages", "custom"]


@pytest.mark.parametrize("sync", [True, False])
def test_no_stream_mode_shows_a_recalled_fact(chat: Chat, sync: bool) -> None:
    chat.say("I live in Atlantis.", conversation="earlier")
    # Not streamed by the model, because this scripted one would lose its tool call.
    model = ScriptedModel(messages=iter([LOOK_UP.model_copy(), "Rain."]), disable_streaming=True)
    agent = create_agent(
        model,
        [weather],
        middleware=[UserMemoryMiddleware(chat.memory, scripted_extractor), ask_first()],
        checkpointer=chat.saver,
    )
    config = chat.memory.config("alice", "first")

    async def collect(given: Any) -> list[Any]:
        return [part async for part in agent.astream(given, config, stream_mode=MODES)]

    def stream(given: Any) -> list[Any]:
        if sync:
            return list(agent.stream(given, config, stream_mode=MODES))
        return asyncio.run(collect(given))

    parts = stream({"messages": [HumanMessage("Will it rain?")]})
    parts += stream(Command(resume={"decisions": [{"type": "approve"}]}))

    assert "Lives in Atlantis" in model.requests[-1][0].text, "nothing was recalled"
    for mode in ("values", "updates", "checkpoints", "tasks", "debug"):
        seen = str([chunk for name, chunk in parts if name == mode])
        assert "TOOL RESULT" in seen, f"the scan finds nothing in {mode}"
    assert "Lives in Atlantis" not in str(parts)
    assert "Fact(" not in str(parts)


def test_an_earlier_tool_call_stays_when_only_thinking_stood_beside_it(chat: Chat) -> None:
    call = AIMessage(
        [{"type": "thinking", "thinking": "", "signature": "SIGNED"}],
        tool_calls=[{"name": "weather", "args": {}, "id": "old"}],
    )
    claude = claude_chat(chat, ["ok"])
    history: list[AnyMessage] = [HumanMessage("Rain?"), call]
    history.append(ToolMessage("Rain", tool_call_id="old"))

    chat.say([*history, AIMessage("Yes."), HumanMessage("Thanks")])

    [payload] = claude.sent
    assert "SIGNED" not in str(payload)
    assert [block["type"] for block in _blocks(payload["messages"][1])] == ["tool_use"]


def test_the_turn_begins_with_the_first_message_of_the_call(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    history = [message for turn in range(10) for message in looked_up(turn)]

    chat.say([*history, HumanMessage("I have a cat.", id="one"), HumanMessage("Go.", id="two")])

    assert [message.id for message in chat.model.requests[0]][-3:] == ["a9", "one", "two"]
    assert len(chat.model.requests[0]) == 42  # All 40 of history, and the two of the turn.


def test_thinking_blocks_in_a_row_go_back_together(chat: Chat) -> None:
    both = thinks("Let me look.", "one", tool="weather")
    both.content = [{"type": "thinking", "thinking": "", "signature": "zero"}, *both.content]
    claude = claude_chat(chat, [both, "Rain."])

    chat.say("Will it rain?")

    assert thinking(claude.sent[-1]) == ["zero", "one"]
    assert claude.check() == 2


def test_the_thread_keeps_the_thinking_that_requests_go_without(chat: Chat) -> None:
    claude_chat(chat, [thinks("Noted.", "one"), "ok"])

    chat.say("Hello")
    chat.say("Go on.")

    thread = chat.agent.get_state(chat.memory.config("alice", "first")).values["messages"]
    assert "one" in str([message.content for message in thread])


def edits_while_it_waits(chat: Chat, message: AnyMessage | RemoveMessage) -> Claude:
    """A turn that waits for approval while the application changes a message of the thread."""
    call = thinks("Let me look.", "one", tool="weather")
    claude = claude_chat(chat, [call, "Rain."], others=[Nudge(), ask_first()])
    old = AIMessage("", tool_calls=[{"name": "weather", "args": {}, "id": "old"}], id="call")
    history: list[AnyMessage] = [HumanMessage("Hi", id="hi"), old]
    history.append(ToolMessage("Sun", tool_call_id="old", id="result"))
    history.append(AIMessage("Sunny.", id="reply"))
    chat.say([*history, HumanMessage("Rain?", id="question")])
    config = chat.memory.config("alice", "first")
    if message.id == "nudge":
        [nudge] = [
            m for m in chat.agent.get_state(config).values["messages"] if m.text == "Be brief."
        ]
        message = RemoveMessage(id=str(nudge.id))
    chat.agent.update_state(config, {"messages": [message]})
    approve(chat, "first")
    return claude


@pytest.mark.parametrize(
    "message",
    [
        HumanMessage("Snow?", id="question"),
        AIMessage("Cloudy.", id="reply"),
        AIMessage("", tool_calls=[{"name": "weather", "args": {"a": 1}, "id": "old"}], id="call"),
        RemoveMessage(id="nudge"),  # What other middleware added before the first model call.
    ],
    ids=["question", "reply", "call", "added"],
)
def test_a_change_under_the_same_ids_ends_the_thinking_before_it(
    chat: Chat, message: AnyMessage
) -> None:
    claude = edits_while_it_waits(chat, message)

    assert thinking(claude.sent[-1]) == []
    assert claude.check() == 0


def test_two_turns_of_one_run_each_get_their_own_facts(chat: Chat, db: Database[Document]) -> None:
    chat.use(replies=["ok"] * 22)
    # More than 20, so that each turn is sent only what fits its own question.
    for thing in ["umbrella", "paella", *(f"pet{n}" for n in range(20))]:
        chat.say(f"I have a {thing}.", conversation="earlier")
    wait_for_search(db)
    both = threading.Barrier(2, timeout=20)

    @tool
    def look() -> str:
        """Wait until the other turn has recalled too."""
        both.wait()
        return "Looked."

    model = ToolThenReply(messages=iter([]), disable_streaming=True)
    agent = create_agent(
        model, [look], middleware=[UserMemoryMiddleware(chat.memory, lambda *a, **k: [])]
    )
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    questions = ["Where is my umbrella?", "Where is my paella?"]
    graph.add_conditional_edges(
        START, lambda _: [Send("agent", {"messages": [HumanMessage(q)]}) for q in questions]
    )
    parent = graph.compile(checkpointer=chat.saver)

    parent.invoke({"messages": []}, chat.memory.config("alice", "first"))

    assert len(model.requests) == 4
    for thing in ("umbrella", "paella"):
        mine = [str(r[0].content) for r in model.requests if f"my {thing}" in r[0].text]
        assert len(mine) == 2 and mine[0] == mine[1] and f"Has a {thing}" in mine[0]


def test_two_runs_that_began_the_same_way_are_not_one(memory: Memory) -> None:
    run = turn_of(memory).run

    assert replace(run) != run


@pytest.mark.parametrize("gone", ["forgotten", "deleted"])
def test_a_checkpoint_that_is_gone_takes_no_new_message(chat: Chat, gone: str) -> None:
    chat.say("I live in Paris.")
    config = chat.agent.get_state(chat.memory.config("alice", "first")).config
    if gone == "forgotten":
        [paris] = chat.memory.current_facts("alice")
        chat.memory.forget("alice", chat.memory.preview("alice", paris.id), keep="all")
    else:
        chat.saver.delete_thread(config["configurable"]["thread_id"])
    agent: Any = chat.agent

    with pytest.raises(ValueError, match="no branches"):
        agent.invoke({"messages": [HumanMessage("Hello again")]}, config)

    assert "Hello again" not in [e.text for e in chat.memory.events("alice", "first")]


def test_the_reply_of_a_long_turn_may_have_been_a_tool_result(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    history: list[AnyMessage] = [HumanMessage("Rain?", id="question")]
    for n in range(21):
        call = {"name": "weather", "args": {}, "id": f"{n}"}
        history.append(AIMessage("", tool_calls=[call]))
        history.append(ToolMessage(f"Rain {n}", tool_call_id=f"{n}", id=f"t{n}"))

    chat.say([SystemMessage("Be kind.", id="kind"), *history, HumanMessage("Thanks", id="now")])

    request = chat.model.requests[0]
    assert [m.id for m in request] == ["kind", "question", "t20", "now"]
    assert isinstance(request[2], AIMessage) and request[2].text == "Rain 20"


def test_a_long_reply_without_any_question_is_left_out(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    history: list[AnyMessage] = [AIMessage("Hi.", id=f"{n}") for n in range(41)]

    chat.say([*history, HumanMessage("Thanks", id="now")])

    assert [m.id for m in chat.model.requests[0]] == ["now"]


def test_a_long_turn_that_was_not_answered_is_left_out(chat: Chat) -> None:
    claude_chat(chat, ["ok"])
    history: list[AnyMessage] = [HumanMessage("Rain?", id="question")]
    history += [AIMessage("Hm.", id=f"{n}") for n in range(40)]
    history.append(AIMessage("", id="open"))

    chat.say([*history, HumanMessage("Thanks", id="now")])

    assert [m.id for m in chat.model.requests[0]] == ["now"]


def test_text_that_is_a_plain_string_stays_beside_thinking(chat: Chat) -> None:
    claude = claude_chat(chat, ["ok"])
    earlier = AIMessage([REDACTED, "Hi."], response_metadata=ANTHROPIC)

    chat.say([HumanMessage("Hello"), earlier, HumanMessage("Go on.")])

    assert "SIGNED" not in str(claude.sent[0])
    assert "Hi." in str(claude.sent[0])


class SpeaksOnce(AgentMiddleware[Any, Any, Any]):
    """Adds a message as if the user's, before the third call of the model."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self.calls += 1
        return {"messages": [HumanMessage("Be brief.")]} if self.calls == 3 else None


@pytest.mark.parametrize(
    "others", [[], [SpeaksOnce()]], ids=["alone", "with a message of other middleware"]
)
def test_after_a_long_turn_all_of_its_questions_and_the_reply_are_sent(
    chat: Chat, others: list[AgentMiddleware[Any, Any, Any]]
) -> None:
    calls = [AIMessage("", tool_calls=[{**LOOK_UP.tool_calls[0], "id": str(n)}]) for n in range(25)]
    chat.use(replies=[*calls, "Booked.", "ok"], tools=[weather], others=others)
    config: Any = {**chat.memory.config("alice", "first"), "recursion_limit": 200}
    asked = [HumanMessage("Book Paris."), HumanMessage("For two.")]
    chat.agent.invoke({"messages": [*asked]}, config)

    chat.say("Change the hotel.")

    sent = [message.text for message in chat.model.requests[-1]]
    assert sent == ["Book Paris.", "For two.", "Booked.", "Change the hotel."]


class KillsAfterTheModel(AgentMiddleware[Any, Any, Any]):
    """Kills the process when the model has answered, before anything of the answer is stored."""

    def after_model(self, state: Any, runtime: Any) -> None:
        os.kill(os.getpid(), signal.SIGKILL)


def killed(message: str, **context: Any) -> list[NewFact]:
    os.kill(os.getpid(), signal.SIGKILL)
    return []


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
@pytest.mark.parametrize("moment", ["message stored", "model answered", "reply stored"])
def test_a_process_killed_in_a_turn_loses_nothing_said_and_nothing_broken_is_sent(
    chat: Chat, db: Database[Document], moment: str
) -> None:
    chat.say("Hello")

    def turn(own: Chat) -> None:
        def die() -> Iterator[AIMessage]:
            os.kill(os.getpid(), signal.SIGKILL)
            yield AIMessage("")

        reply = [thinks("Paris is booked.", "lost")]
        if moment == "message stored":
            own.use(replies=die())
        elif moment == "model answered":
            own.use(replies=reply, others=[KillsAfterTheModel()])
        else:
            own.use(killed, reply)
        own.say("Book Paris")

    process = in_another_process(turn, db)
    process.join(30)
    assert process.exitcode == -signal.SIGKILL
    said = [event.text for event in chat.memory.events("alice", "first")]
    stored_reply = ["Paris is booked."] if moment == "reply stored" else []
    assert said == ["Hello", "ok", "Book Paris", *stored_reply], "as far as it came"

    claude = claude_chat(chat, [thinks("Let me look.", "one", tool="weather"), "Rain."])
    chat.say("Will it rain?")

    assert claude.check() == 1
    [*_, request] = claude.sent
    assert ("Paris is booked." in str(request["messages"])) == bool(stored_reply)
    assert "lost" not in thinking(request)
    assert [event.text for event in chat.memory.events("alice", "first")][-2:] == [
        "Will it rain?",
        "Rain.",
    ]

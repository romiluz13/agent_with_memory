"""`max_history_tokens`: how much of the history before the current turn a request carries."""

from collections.abc import Iterable, Sequence
from typing import Any

import pytest
from conftest import LOOK_UP, Chat, ScriptedModel, scripted_extractor, weather
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from agent_with_memory import UserMemoryMiddleware


def limited(
    chat: Chat,
    limit: int,
    replies: Iterable[AIMessage | str] = ("ok",) * 9,
    tools: Sequence[BaseTool] = (),
    system_prompt: str | None = None,
) -> Chat:
    chat.model = ScriptedModel(messages=iter(replies))
    middleware = UserMemoryMiddleware(chat.memory, scripted_extractor, max_history_tokens=limit)
    chat.agent = create_agent(
        chat.model,
        tools,
        middleware=[middleware],
        checkpointer=chat.saver,
        system_prompt=system_prompt,
    )
    return chat


# LangChain's approximate count takes 4 characters, the role among them, for a token, and 3 tokens
# for each message. So each of these two is 103 tokens, and a turn of them is 206.
def question(n: int) -> HumanMessage:
    return HumanMessage("q" * 396, id=f"q{n}")


def answer(n: int) -> AIMessage:
    return AIMessage("a" * 391, id=f"a{n}")


def turns(count: int) -> list[AnyMessage]:
    return [message for n in range(count) for message in (question(n), answer(n))]


def sent(chat: Chat, *history: AnyMessage) -> list[str | None]:
    """The ids of the history that the model is sent before a new message."""
    chat.say([*history, HumanMessage("Go on.", id="now")])
    ids = [message.id for message in chat.model.requests[0]]
    assert ids[-1] == "now"
    return ids[:-1]


def test_a_history_over_the_limit_loses_its_oldest_turns(chat: Chat) -> None:
    assert sent(limited(chat, 450), *turns(5)) == ["q3", "a3", "q4", "a4"]


def test_a_last_turn_longer_than_the_limit_goes_too(chat: Chat) -> None:
    assert sent(limited(chat, 205), *turns(3)) == []


def summary(length: int) -> HumanMessage:
    """What `SummarizationMiddleware` puts first. 396 characters are 103 tokens."""
    mark = {"lc_source": "summarization"}
    return HumanMessage("s" * length, id="summary", additional_kwargs=mark)


def test_a_summary_stays_and_counts(chat: Chat) -> None:
    # 420 tokens would hold two turns of 206. With the summary's 103 they hold one.
    assert sent(limited(chat, 420), summary(396), *turns(3)) == ["summary", "q2", "a2"]


def test_a_summary_longer_than_the_limit_goes(chat: Chat) -> None:
    assert sent(limited(chat, 420), summary(4000), *turns(3)) == ["q1", "a1", "q2", "a2"]


def test_thinking_is_removed_before_the_history_is_counted(chat: Chat) -> None:
    thought = {"type": "thinking", "thinking": "t" * 4000, "signature": "s"}
    said = {"type": "text", "text": "Sunny."}
    history: list[AnyMessage] = [HumanMessage("Rain?", id="q"), AIMessage([thought, said], id="a")]

    assert sent(limited(chat, 50), *history) == ["q", "a"]


def looked_up(n: int) -> list[AnyMessage]:
    """A turn that used a tool: about 143 tokens, 102 of them the result."""
    call = {"name": "weather", "args": {}, "id": f"call{n}"}
    return [
        HumanMessage("Rain?", id=f"q{n}"),
        AIMessage("", tool_calls=[call], id=f"c{n}"),
        ToolMessage("r" * 385, tool_call_id=f"call{n}", id=f"t{n}"),
        AIMessage("Yes.", id=f"a{n}"),
    ]


LAST = ["q1", "c1", "t1", "a1"]


# 120 tokens hold the result and the reply of the last turn, but not its question.
@pytest.mark.parametrize(
    ("limit", "kept"), [(120, []), (200, LAST), (300, ["q0", "c0", "t0", "a0", *LAST])]
)
def test_no_tool_call_loses_its_result_and_the_history_starts_with_the_user(
    chat: Chat, limit: int, kept: list[str]
) -> None:
    assert sent(limited(chat, limit), *looked_up(0), *looked_up(1)) == kept


# 250 tokens hold the second question and the reply, but not the first question too.
@pytest.mark.parametrize("limit, kept", [(250, []), (320, ["q0", "more", "a0"])])
def test_two_messages_of_one_turn_are_kept_or_cut_together(
    chat: Chat, limit: int, kept: list[str]
) -> None:
    more = HumanMessage("m" * 396, id="more")
    assert sent(limited(chat, limit), question(0), more, answer(0)) == kept


def test_a_message_that_middleware_added_does_not_begin_a_turn(chat: Chat) -> None:
    call = {"name": "weather", "args": {}, "id": "call"}
    history: list[AnyMessage] = [
        question(0),
        AIMessage("", tool_calls=[call], id="c"),
        HumanMessage("Be brief.", id="added"),
        ToolMessage("Sun.", tool_call_id="call", id="t"),
        AIMessage("Yes.", id="a"),
    ]

    # Enough for all but the question.
    assert sent(limited(chat, 40), *history) == []


def test_the_current_turn_the_system_prompt_and_the_facts_are_never_cut(chat: Chat) -> None:
    chat.say("I live in Paris.", conversation="before")
    prompt = "p" * 4000
    limited(chat, 1, [LOOK_UP, "Rain."], [weather], prompt)
    kind = SystemMessage("k" * 4000, id="kind")
    now = HumanMessage("n" * 4000, id="now")

    chat.say([kind, *turns(2), now])

    first, second = chat.model.requests
    assert [m.text for m in first[:2]] == [prompt, kind.text]
    assert [m.id for m in first[1:]] == ["kind", "now"]
    assert "Lives in Paris" in first[-1].text
    assert first[-1].text.endswith(now.text)
    assert [m.text for m in second[-2:]] == ["LET ME LOOK", "TOOL RESULT"]


# Two messages are kept: the tool's call and its result. So the question goes into the summary.
@pytest.mark.parametrize("length", [4000, 40])
def test_a_summary_that_took_the_question_in_is_cut_and_the_question_stays(
    chat: Chat, length: int
) -> None:
    summarizer = ScriptedModel(messages=iter(["S" * length] * 9))
    summarizes = SummarizationMiddleware(summarizer, trigger=("messages", 3), keep=("messages", 2))
    chat.say("I live in Paris.", conversation="before")
    chat.model = ScriptedModel(messages=iter([LOOK_UP, "Rain."]))
    middleware = UserMemoryMiddleware(chat.memory, scripted_extractor, max_history_tokens=50)
    both: list[AgentMiddleware[Any, Any, Any]] = [middleware, summarizes]
    chat.agent = create_agent(chat.model, [weather], middleware=both, checkpointer=chat.saver)

    chat.say("Will it rain?")

    assert summarizer.requests, "the question was summarized"
    last = chat.model.requests[-1]
    assert [m.type for m in last] == ["human", "ai", "tool"]
    if length > 200:
        assert last[0].text.endswith("Will it rain?") and "SSSS" not in chat.model.last_request
        assert "Lives in Paris" in last[0].text, "what was recalled goes with the question"
    else:
        assert "S" * length in last[0].text, "a summary that fits stays"


def test_the_limit_of_40_messages_keeps_a_turn_whole_too(chat: Chat) -> None:
    more = HumanMessage("And?", id="more")
    history: list[AnyMessage] = [HumanMessage("Why?", id="first"), more, AIMessage("So.", id="so")]
    # 37 more messages, so that 40 end between the two questions.
    for n in range(18):
        history += [HumanMessage("Hm?", id=f"h{n}"), AIMessage("Hm.", id=f"m{n}")]
    history.append(HumanMessage("Well?", id="well"))
    history.append(AIMessage("Well.", id="good"))

    ids = sent(chat, *history)

    assert ids[0] == "h0", "neither of the two questions"


def test_what_was_sent_in_a_turn_stays_the_same_in_its_later_calls(chat: Chat) -> None:
    limited(chat, 450, [LOOK_UP, "Rain."], [weather])

    chat.say([*turns(5), HumanMessage("Rain?", id="now")])

    first, second = chat.model.requests
    assert [m.id for m in first] == ["q3", "a3", "q4", "a4", "now"]
    assert second[: len(first)] == first


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_1_is_refused(chat: Chat, limit: int) -> None:
    with pytest.raises(ValueError, match="max_history_tokens"):
        limited(chat, limit)


def over_limit(chat: Chat, keep: int, replies: Sequence[AIMessage | str]) -> None:
    """A limit of 50 tokens, and a summary of 1,000 that keeps only the newest `keep` messages."""
    summarizer = ScriptedModel(messages=iter(["S" * 4000] * 9))
    summarizes = SummarizationMiddleware(
        summarizer, trigger=("messages", 4), keep=("messages", keep)
    )
    chat.say("I live in Paris.", conversation="before")
    chat.model = ScriptedModel(messages=iter(replies))
    middleware = UserMemoryMiddleware(chat.memory, scripted_extractor, max_history_tokens=50)
    both: list[AgentMiddleware[Any, Any, Any]] = [middleware, summarizes]
    chat.agent = create_agent(chat.model, [weather], middleware=both, checkpointer=chat.saver)


def test_a_summary_over_the_limit_that_holds_the_turns_tool_calls_stays(chat: Chat) -> None:
    again = AIMessage("Once more.", tool_calls=[{"name": "weather", "args": {}, "id": "2"}])
    over_limit(chat, 2, [LOOK_UP, again, "Rain."])

    chat.say("Will it rain?")

    last = chat.model.requests[-1]
    assert [m.type for m in last] == ["human", "human", "ai", "tool"]
    assert last[0].text.endswith("Will it rain?") and "Lives in Paris" in last[0].text
    assert "S" * 4000 in last[1].text, "the first call is in no other place"


def test_a_question_that_a_summary_took_alone_of_two_is_still_sent(chat: Chat) -> None:
    over_limit(chat, 3, [LOOK_UP, "Rain."])

    chat.say([HumanMessage("I am in Oslo."), HumanMessage("Will it rain?")])

    last = chat.model.requests[-1]
    assert [m.type for m in last] == ["human", "human", "ai", "tool"]
    assert last[0].text == "I am in Oslo."
    assert last[1].text.endswith("Will it rain?")

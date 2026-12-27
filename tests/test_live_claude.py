"""What only Claude can tell: that it accepts the requests, and how the extractor's instructions do.

It costs a little, so a key alone does not run it:
`AGENT_WITH_MEMORY_LIVE=1 ANTHROPIC_API_KEY=... uv run pytest tests/test_live_claude.py -s`
Each test also runs at the stand-in of `claude_stand_in.py`, so that what is written here runs.
"""

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from anthropic import BadRequestError
from claude_stand_in import Payload, Reply, said, stand_in, thinking
from conftest import Chat, scripted_extractor, weather
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from models import claude
from pydantic import SecretStr
from test_claude_requests import Claude

from agent_with_memory import Extractor, Fact, UserMemoryMiddleware

live = pytest.mark.skipif(
    os.environ.get("AGENT_WITH_MEMORY_LIVE") != "1" or "ANTHROPIC_API_KEY" not in os.environ,
    reason="not run: set AGENT_WITH_MEMORY_LIVE=1 and ANTHROPIC_API_KEY, it costs a little",
)


class Sent(Claude):
    """Also keeps each request as the model got it."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[list[BaseMessage]] = []

    def _keep(self, request: ModelRequest[Any]) -> None:
        super()._keep(request)
        assert request.system_message
        self.requests.append([request.system_message, *request.messages])


def conversation(chat: Chat, **where: Any) -> None:
    """Turns whose recall changes, one with a tool call, at the Claude that `where` leads to."""
    model = ChatAnthropic(
        model_name="claude-sonnet-5-6",
        max_tokens_to_sample=16000,
        timeout=None,
        stop=None,
        effort="high",
        # An error is already what Sonnet 5.6 does. Named, so that another model does it too.
        thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
        betas=["thinking-binding-controls-2026-08-01"],
        **where,
    )
    sent_to_claude = Sent()
    agent = create_agent(
        model,
        [weather],
        system_prompt="Answer in one short sentence.",
        middleware=[UserMemoryMiddleware(chat.memory, scripted_extractor), sent_to_claude],
        checkpointer=chat.saver,
    )
    config = chat.memory.config("alice", "first")
    history: list[HumanMessage | AIMessage] = []
    for n in range(22):
        history += [HumanMessage(f"Remember the number {n}."), AIMessage("Done.")]

    agent.invoke({"messages": [*history, HumanMessage("I live in Paris.")]}, config)
    puzzle = "Look up the weather. Then: is 3599 a prime number, and if not, what divides it?"
    agent.invoke({"messages": [HumanMessage(puzzle)]}, config)
    agent.invoke({"messages": [HumanMessage("I live in Rome.")]}, config)
    # Facts are recalled before they are extracted, so only now has what is recalled changed.
    agent.invoke({"messages": [HumanMessage("Where do I live?")]}, config)

    assert "Lives in Rome" in str(sent_to_claude.sent[-1]["messages"])
    assert sent_to_claude.check() > 0, "no thinking block came back, so this showed nothing"

    # Only a refusal shows that Claude checked the requests above at all.
    system, oldest, *later = next(
        request
        for request, sent in zip(sent_to_claude.requests, sent_to_claude.sent, strict=True)
        if thinking(sent)
    )
    asking = model.bind_tools([weather])
    asking.invoke([system, oldest, *later])
    changed = oldest.model_copy(update={"content": "Something else."})
    with pytest.raises(BadRequestError, match="bound to a different conversation"):
        asking.invoke([system, changed, *later])


@live
def test_claude_accepts_every_request_of_a_conversation(chat: Chat) -> None:
    conversation(chat)


def test_the_conversation_runs_at_the_stand_in(chat: Chat) -> None:
    with stand_in() as server:
        conversation(chat, base_url=server.url, api_key=SecretStr("made-up"))

    assert server.refused == ["messages.41.content.0: Invalid `signature` in `thinking` block. "
                              "The block is bound to a different conversation."]  # fmt: skip


def judge(extractor: Extractor) -> dict[str, int]:
    """Run `extraction_cases.json`, count what a machine can judge, and print the rest."""
    counts = dict.fromkeys(("words of `not`", "wrong `replaces`", "should save nothing"), 0)
    now = datetime.now(UTC)
    for case in json.loads((Path(__file__).parent / "extraction_cases.json").read_text()):
        texts = case.get("facts", [])
        facts = [Fact(str(n), text, "event", now, True, ()) for n, text in enumerate(texts, 1)]
        found = extractor(
            case["message"], previous_reply=case.get("previous_reply"), current_facts=facts[::-1]
        )
        saved = " | ".join(fact.text for fact in found)
        counts["words of `not`"] += sum(word.lower() in saved.lower() for word in case["not"])
        replaced = sorted(int(id) for fact in found for id in fact.replaces)
        counts["wrong `replaces`"] += replaced != case.get("replaces", [])
        counts["should save nothing"] += bool(found) and not case["save"]
        print(f"{case['message']!r}\n  expected: {case['save']}\n  saved: {saved or 'nothing'}")
    print(counts)
    return counts


def judged_at_claude(**where: str) -> dict[str, int]:
    """With the extractor of `demo --claude`."""
    key = where.pop("key", "") or os.environ["ANTHROPIC_API_KEY"]
    return judge(claude(key, **where).models("", 0)[1])


@live
def test_the_extractor_keeps_its_rules_on_claude() -> None:
    assert not any(judged_at_claude().values())


@pytest.mark.parametrize(
    ("answer", "counts"),
    [
        (lambda message: [], [0, 3, 0]),
        # Keeps every message as it is, and replaces the first fact, if there is one.
        (lambda message: [{"text": message, "replaces": [1]}], [15, 3, 12]),
    ],
    ids=["saves nothing", "saves everything"],
)
def test_the_cases_are_counted_at_the_stand_in(
    answer: Callable[[str], list[Payload]], counts: list[int]
) -> None:
    def extraction(request: Payload) -> Reply:
        message = json.loads(request["messages"][-1]["content"])["message"]
        return Reply([said(json.dumps({"facts": answer(message)}))])

    with stand_in(extraction) as server:
        assert list(judged_at_claude(key="made-up", url=server.url).values()) == counts

    assert server.refused == []

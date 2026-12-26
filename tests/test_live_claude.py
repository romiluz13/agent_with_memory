"""The same requests at Claude's own API, which refuses one whose thinking is out of place.

It costs a little, so a key alone does not run it:
`AGENT_WITH_MEMORY_LIVE=1 ANTHROPIC_API_KEY=... uv run pytest tests/test_live_claude.py`
"""

import os
from typing import Any

import pytest
from anthropic import BadRequestError
from conftest import Chat, scripted_extractor, weather
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from test_claude_requests import Claude, thinking

from agent_with_memory import UserMemoryMiddleware


class Sent(Claude):
    """Also keeps each request as the model got it."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[list[BaseMessage]] = []

    def _keep(self, request: ModelRequest[Any]) -> None:
        super()._keep(request)
        assert request.system_message
        self.requests.append([request.system_message, *request.messages])


@pytest.mark.skipif(
    os.environ.get("AGENT_WITH_MEMORY_LIVE") != "1" or "ANTHROPIC_API_KEY" not in os.environ,
    reason="not run: set AGENT_WITH_MEMORY_LIVE=1 and ANTHROPIC_API_KEY, it costs a little",
)
def test_claude_accepts_every_request_of_a_conversation(chat: Chat) -> None:
    model = ChatAnthropic(
        model_name="claude-sonnet-5-6",
        max_tokens_to_sample=16000,
        timeout=None,
        stop=None,
        effort="high",
        # An error is already what Sonnet 5.6 does. Named, so that another model does it too.
        thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
        betas=["thinking-binding-controls-2026-08-01"],
    )
    claude = Sent()
    agent = create_agent(
        model,
        [weather],
        system_prompt="Answer in one short sentence.",
        middleware=[UserMemoryMiddleware(chat.memory, scripted_extractor), claude],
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

    assert "Lives in Rome" in str(claude.sent[-1]["messages"])
    assert claude.check() > 0, "no thinking block came back, so this showed nothing"

    # Only a refusal shows that Claude checked the requests above at all.
    system, oldest, *later = next(
        request
        for request, sent in zip(claude.requests, claude.sent, strict=True)
        if thinking(sent)
    )
    asking = model.bind_tools([weather])
    asking.invoke([system, oldest, *later])
    changed = oldest.model_copy(update={"content": "Something else."})
    with pytest.raises(BadRequestError, match="bound to a different conversation"):
        asking.invoke([system, changed, *later])

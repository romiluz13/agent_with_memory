"""The stand-in refuses what Anthropic publishes that Claude refuses, or its tests prove nothing."""

from typing import Any

import pytest
from anthropic import Anthropic, BadRequestError
from claude_stand_in import StandIn, stand_in

ASK: Any = {"model": "claude-sonnet-5-6", "max_tokens": 100}
HELLO: Any = {"role": "user", "content": "Hello"}
WEATHER = {"name": "weather", "input_schema": {"type": "object", "properties": {}}}


def client(server: StandIn) -> Anthropic:
    return Anthropic(api_key="made-up", base_url=server.url, max_retries=0)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"temperature": 0.5}, "temperature"),
        ({"thinking": {"type": "disabled"}}, "disabled"),
        ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "enabled"),
        ({"thinking": {"type": "adaptive", "block_binding": {}}}, "block_binding"),
        ({"output_config": {"effort": "tiny"}}, "effort"),
        ({"model": "claude-sonnet-4-5"}, "not a current model"),
        ({"tool_choice": {"type": "any"}}, "tool_choice"),
        ({"messages": [HELLO, {"role": "assistant", "content": "Hi,"}]}, "prefill"),
        ({"invented": True}, "Extra inputs"),
        ({"output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}},
         "additionalProperties"),
    ],
)  # fmt: skip
def test_a_request_that_breaks_a_published_rule_is_refused(
    change: dict[str, Any], why: str
) -> None:
    request = {**ASK, "messages": [HELLO], **change}
    with stand_in() as server, pytest.raises(BadRequestError, match=why):
        client(server).post("/v1/messages", cast_to=object, body=request)


def test_thinking_that_is_sent_back_unchanged_is_accepted() -> None:
    with stand_in() as server:
        claude = client(server)
        reply = claude.messages.create(**ASK, messages=[HELLO])
        content = [block.to_dict() for block in reply.content]
        history: Any = [HELLO, {"role": "assistant", "content": content}, HELLO]

        claude.messages.create(**ASK, messages=history)

        assert server.refused == []


@pytest.mark.parametrize("changed", ["system", "tools", "message", "thinking", "signature"])
def test_thinking_after_anything_that_has_changed_is_refused(changed: str) -> None:
    with stand_in() as server:
        claude = client(server)
        reply = claude.messages.create(**ASK, messages=[HELLO])
        content = [block.to_dict() for block in reply.content]
        request: Any = {**ASK}
        first = HELLO
        match changed:
            case "system":
                request["system"] = "Be brief."
            case "tools":
                request["tools"] = [WEATHER]
            case "message":
                first = {**HELLO, "content": "Good day"}
            case "thinking":
                content[0]["thinking"] = "Something else."
            case "signature":
                content[0]["signature"] = "forged"
        request["messages"] = [first, {"role": "assistant", "content": content}, HELLO]

        with pytest.raises(BadRequestError, match=r"signature|cannot be modified"):
            claude.messages.create(**request)

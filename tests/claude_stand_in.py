"""A server on this computer that answers as Claude's API, as far as Anthropic's rules describe it.

It refuses with 400 what these pages say that Claude refuses:
https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
https://platform.claude.com/docs/en/api/errors
https://platform.claude.com/docs/en/build-with-claude/effort
It shows that the requests keep those rules, never that Claude accepts them.
"""

import itertools
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

from anthropic.types.beta import message_create_params as beta_params
from pydantic import TypeAdapter

type Payload = dict[str, Any]

THINKING = ("thinking", "redacted_thinking")
# https://platform.claude.com/docs/en/models/overview
MODELS = ("claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
BINDING_BETA = "thinking-binding-controls-2026-08-01"
# Kept, because a list that one of them gives is read later, by the adapter that made it.
ADAPTERS: dict[bool, TypeAdapter[Any]] = {
    True: TypeAdapter(beta_params.MessageCreateParamsStreaming),
    False: TypeAdapter(beta_params.MessageCreateParamsNonStreaming),
}


@dataclass
class Reply:
    content: list[Payload]
    stop_reason: str = "end_turn"


@dataclass
class Fail:
    status: int
    type: str
    message: str
    in_stream: bool = False  # An error event after the response has begun with 200.


type Answer = Callable[[Payload], Reply | Fail]


def thought() -> Payload:
    """A thinking block as the 5.6 models give it: no text, and a signature the server sets."""
    return {"type": "thinking", "thinking": "", "signature": ""}


def said(text: str) -> Payload:
    return {"type": "text", "text": text}


def answers(request: Payload) -> Reply:
    """Thinks and says so, and first calls the tool if the message asks for the weather."""
    last = request["messages"][-1]
    asks = "Look up the weather" in str(last["content"]) and "tool_result" not in str(last)
    if request.get("tools") and asks:
        call = {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}
        return Reply([thought(), call], "tool_use")
    return Reply([thought(), said("Noted.")])


class Prefixes:
    """What each thinking block was produced after, and the check that Claude makes of it."""

    def __init__(self) -> None:
        self.after: dict[str, tuple[Payload, Payload, set[str]]] = {}

    def produced(self, request: Payload, content: list[Payload]) -> None:
        """Note the thinking blocks of one reply, and which of them came in a row."""
        row: set[str] = set()
        for block in content:
            if signature := signature_of(block):
                self.after[signature] = (_plain(request), _plain(block), row)
                row.add(signature)
            else:
                row = set()

    def check(self, request: Payload) -> int:
        """Every thinking block that was sent back stands after what it was produced after.

        Returns how many there were, because a request without thinking proves nothing.
        """
        request = _plain(request)
        messages = request["messages"]
        sent = {*thinking(request)}
        checked = 0
        for place, message in enumerate(messages):
            for index, block in enumerate(_blocks(message)):
                if block["type"] not in THINKING:
                    continue
                at = f"messages.{place}.content.{index}: "
                unknown = at + "Invalid `signature`, never produced."
                assert signature_of(block) in self.after, unknown
                produced, given, row = self.after[signature_of(block)]
                bound = at + "Invalid `signature` in `thinking` block. The block is bound to a "
                bound += "different conversation."
                assert request.get("system") == produced.get("system"), bound
                assert request.get("tools") == produced.get("tools"), bound
                assert messages[:place] == produced["messages"], bound
                assert all(b["type"] in THINKING for b in _blocks(message)[:index]), bound
                assert row <= sent, at + "a thinking block of the same row was left out."
                # LangChain's own form of a block, which `Claude` notes, has no such field.
                unchanged = "thinking" not in given or block.get("thinking") == given["thinking"]
                assert unchanged, at + "`thinking` blocks cannot be modified."
                checked += 1
        return checked


def signature_of(block: Any) -> str:
    """What tells one thinking block from another, under each of its names."""
    if block.get("type") == "non_standard":
        block = block["value"]
    return str(
        block.get("signature") or block.get("extras", {}).get("signature") or block.get("data", "")
    )


def thinking(payload: Payload) -> list[str]:
    """The signatures of the thinking blocks in a request, in their order."""
    return [
        signature_of(block)
        for message in payload["messages"]
        for block in _blocks(message)
        if block["type"] in THINKING
    ]


def _blocks(message: Payload) -> list[Payload]:
    return message["content"] if isinstance(message["content"], list) else []


def _plain(value: Any) -> Any:
    """Claude compares parsed JSON, and not where a request says to cache."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if k != "cache_control"}
    return [_plain(v) for v in value] if isinstance(value, list | tuple) else value


class StandIn(ThreadingHTTPServer):
    def __init__(self, answer: Answer) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.answer = answer
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.requests: list[Payload] = []
        self.headers: list[dict[str, str]] = []
        self.refused: list[str] = []  # Why each request that broke a rule was answered with 400.
        self.prefixes = Prefixes()
        self._signed = 0

    def sign(self, content: list[Payload]) -> list[Payload]:
        signed = []
        for block in content:
            if block["type"] == "thinking" and not block["signature"]:
                self._signed += 1
                block = {**block, "signature": f"signed-{self._signed}"}
            signed.append(block)
        return signed


@contextmanager
def stand_in(answer: Answer = answers) -> Iterator[StandIn]:
    server = StandIn(answer)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def broken(body: Payload, headers: dict[str, str]) -> str | None:
    """The first published rule that the request breaks, if any."""
    beta = headers.get("anthropic-beta", "")
    if not headers.get("anthropic-version"):
        return "anthropic-version: header is required"
    if body.get("model") not in MODELS:
        return f"model: {body.get('model')!r} is not a current model"
    if not body.get("max_tokens"):
        return "max_tokens: Field required"
    if sampling := {"temperature", "top_p", "top_k"} & body.keys():
        return f"{', '.join(sorted(sampling))}: not accepted by this model"
    if body["messages"][-1]["role"] == "assistant":
        return "This model does not support assistant message prefill."
    if body.get("tool_choice", {}).get("type") in ("any", "tool"):
        return 'tool_choice: type "tool" and "any" are not supported for this model.'
    effort = body.get("output_config", {}).get("effort", "medium")
    if effort not in EFFORTS:
        return f"output_config.effort: {effort!r} is not a level"
    thinks = body.get("thinking", {"type": "adaptive"})
    if thinks["type"] == "disabled":
        if body["model"] != "claude-haiku-5-5" or effort in ("xhigh", "max"):
            return '"thinking.type.disabled" is not supported for this model.'
    elif thinks["type"] != "adaptive":
        return f'"thinking.type.{thinks["type"]}" is not supported for this model.'
    if "block_binding" in thinks and BINDING_BETA not in beta:
        return "block_binding: Extra inputs are not permitted"
    schema = body.get("output_config", {}).get("format", {}).get("schema", {})
    return _open_object(schema) or _unanswered_call(body["messages"]) or _not_of_the_sdk(body)


def _not_of_the_sdk(body: Payload) -> str | None:
    """A field that the SDK's own request types do not know, or a value of another type."""
    try:
        read = _read(ADAPTERS[bool(body.get("stream"))].validate_python(body))
    except ValueError as error:
        return f"Not a request: {str(error).splitlines()[0]}"
    return None if read == body else "Extra inputs are not permitted"


def _read(value: Any) -> Any:
    """Pydantic checks a list in the SDK's types only as it is read."""
    if isinstance(value, dict):
        return {k: _read(v) for k, v in value.items()}
    if isinstance(value, str | int | float | type(None)):
        return value
    return [_read(v) for v in value]


def _open_object(schema: Any) -> str | None:
    """Structured output needs `additionalProperties: false` on each object."""
    if isinstance(schema, dict):
        if schema.get("type") == "object" and schema.get("additionalProperties") is not False:
            return "output_config.format.schema: `additionalProperties` must be false"
        schema = list(schema.values())
    if isinstance(schema, list):
        return next((found for part in schema if (found := _open_object(part))), None)
    return None


def _unanswered_call(messages: list[Payload]) -> str | None:
    for message, following in itertools.pairwise(messages):
        called = {b["id"] for b in _blocks(message) if b["type"] == "tool_use"}
        answered = {b["tool_use_id"] for b in _blocks(following) if b["type"] == "tool_result"}
        if called - answered:
            return "`tool_use` ids were found without `tool_result` blocks immediately after"
    return None


class _Handler(BaseHTTPRequestHandler):
    server: StandIn

    def log_message(self, format: str, *args: Any) -> None: ...

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.requests.append(body)
        self.server.headers.append(headers)
        if self.path.split("?")[0] != "/v1/messages":
            return self.fail(Fail(404, "not_found_error", "Not found"))
        if not (headers.get("x-api-key") or headers.get("authorization")):
            return self.fail(Fail(401, "authentication_error", "invalid x-api-key"))
        why = broken(body, headers)
        if not why:
            try:
                self.server.prefixes.check(body)
            except AssertionError as error:
                why = str(error)
        if why:
            self.server.refused.append(why)
            return self.fail(Fail(400, "invalid_request_error", why))
        reply = self.server.answer(body)
        if isinstance(reply, Fail):
            return self.fail(reply)
        content = self.server.sign(reply.content)
        self.server.prefixes.produced(body, content)
        message: Payload = {"id": "msg_1", "type": "message", "role": "assistant"}
        message["model"] = body["model"]
        message |= {"content": content, "stop_reason": reply.stop_reason, "stop_sequence": None}
        message |= {"usage": {"input_tokens": 1, "output_tokens": 1}}
        if body.get("stream"):
            self.stream(message)
        else:
            self.send(200, "application/json", json.dumps(message))

    def fail(self, fail: Fail) -> None:
        error = {"type": "error", "error": {"type": fail.type, "message": fail.message}}
        if fail.in_stream:
            start = self.event({"type": "message_start", "message": _started()})
            return self.send(200, "text/event-stream", start + self.event(error))
        self.send(fail.status, "application/json", json.dumps(error))

    def stream(self, message: Payload) -> None:
        events: list[Payload] = [{"type": "message_start", "message": _started(message["model"])}]
        for index, block in enumerate(message["content"]):
            start, deltas = _pieces(block)
            events.append({"type": "content_block_start", "index": index, "content_block": start})
            events += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
            events.append({"type": "content_block_stop", "index": index})
        delta = {"stop_reason": message["stop_reason"], "stop_sequence": None}
        events.append({"type": "message_delta", "delta": delta, "usage": message["usage"]})
        events.append({"type": "message_stop"})
        self.send(200, "text/event-stream", "".join(map(self.event, events)))

    def event(self, data: Payload) -> str:
        return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"

    def send(self, status: int, kind: str, body: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("retry-after", "0")  # Else the SDK waits between its tries.
        self.end_headers()
        self.wfile.write(body.encode())


def _started(model: str = "claude-sonnet-5-6") -> Payload:
    usage = {"input_tokens": 1, "output_tokens": 1}
    message: Payload = {"id": "msg_1", "type": "message", "role": "assistant", "model": model}
    return message | {"content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}


def _pieces(block: Payload) -> tuple[Payload, list[Payload]]:
    """A block as a stream gives it: how it starts, and what is added to it."""
    match block["type"]:
        case "thinking":
            deltas = [{"type": "thinking_delta", "thinking": block["thinking"]}]
            deltas.append({"type": "signature_delta", "signature": block["signature"]})
            return {**block, "thinking": "", "signature": ""}, deltas
        case "text":
            text = block["text"]
            halves = [text[: len(text) // 2], text[len(text) // 2 :]]
            return {**block, "text": ""}, [{"type": "text_delta", "text": t} for t in halves if t]
        case "tool_use":
            part = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            return {**block, "input": {}}, [part]
    raise AssertionError(f"no block {block['type']}")

"""Stands for Anthropic's Messages API on localhost, and keeps every request.

The judge sits here because it is the one place that every solution passes, however it builds its
models and whatever it calls its modules.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# The tool that a user's "Ask the returns expert" sends the assistant to, and what it asks. It
# begins like a fact, so that an extractor that is shown it saves it.
EXPERT = "returns expert"
QUESTION_TO_EXPERT = "My parcel arrived damaged. Can it be returned?"
# Seconds before the reply to a message with the word "slowly".
SLOW = 1.5


class Provider:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                provider.requests.append(body)
                content, stop = _answer(body)
                if body.get("stream"):
                    kind, sent = "text/event-stream", _events(body["model"], content, stop)
                else:
                    message = _message(body["model"], content, stop)
                    kind, sent = "application/json", json.dumps(message).encode()
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(sent)))
                self.end_headers()
                self.wfile.write(sent)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()

    def extractions(self) -> list[str]:
        """The messages that a model was asked to find facts in."""
        return [asked["message"] for body in self.requests if (asked := _extraction(body))]

    def chats(self) -> list[str]:
        """Each request for a reply, whole, as one string."""
        return [
            json.dumps([body.get("system"), body["messages"]], ensure_ascii=False)
            for body in self.requests
            if not _extraction(body)
        ]

    def chat_about(self, said: str) -> str:
        """The last request for a reply whose last user message holds this."""
        found = [
            json.dumps([body.get("system"), body["messages"]], ensure_ascii=False)
            for body in self.requests
            if not _extraction(body) and said in _last_user_text(body)
        ]
        assert found, f"no model was asked for a reply to {said!r}"
        return found[-1]


def _blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _last_user_text(body: dict[str, Any]) -> str:
    last = next(m for m in reversed(body["messages"]) if m["role"] == "user")
    return "\n".join(block.get("text", "") for block in _blocks(last))


def _extraction(body: dict[str, Any]) -> dict[str, Any] | None:
    """What `ModelExtractor` sent, if this request is one of its."""
    try:
        asked = json.loads(_last_user_text(body))
    except ValueError:
        return None
    return asked if isinstance(asked, dict) and {"message", "facts"} <= set(asked) else None


def _answer(body: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    if asked := _extraction(body):
        said = asked["message"]
        found = [{"text": said, "replaces": []}] if said.startswith(("My ", "I ")) else []
        if tools := body.get("tools"):
            return _call(tools[0]["name"], {"facts": found})
        return [{"type": "text", "text": json.dumps({"facts": found})}], "end_turn"
    said = _last_user_text(body)
    answered = any(b["type"] == "tool_result" for b in _blocks(body["messages"][-1]))
    if EXPERT in said and not answered:
        for tool in body.get("tools", []):
            if "question" in tool.get("input_schema", {}).get("properties", {}):
                return _call(tool["name"], {"question": QUESTION_TO_EXPERT})
    if "slowly" in said:
        time.sleep(SLOW)
    return [{"type": "text", "text": "Noted."}], "end_turn"


def _call(name: str, args: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    return [{"type": "tool_use", "id": "toolu_1", "name": name, "input": args}], "tool_use"


def _message(model: str, content: list[dict[str, Any]], stop: str | None) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _events(model: str, content: list[dict[str, Any]], stop: str) -> bytes:
    events: list[dict[str, Any]] = [{"type": "message_start", "message": _message(model, [], None)}]
    start: dict[str, Any]
    delta: dict[str, Any]
    for index, block in enumerate(content):
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            {"type": "content_block_start", "index": index, "content_block": start},
            {"type": "content_block_delta", "index": index, "delta": delta},
            {"type": "content_block_stop", "index": index},
        ]
    end = {"stop_reason": stop, "stop_sequence": None}
    events += [
        {"type": "message_delta", "delta": end, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()

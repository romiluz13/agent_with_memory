"""The HTTP side of the demo: this computer only, and only its own page may change anything."""

import json
from collections.abc import Callable
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from actions import Demo
from pymongo.errors import PyMongoError
from scripted import AskedFailure, Talker

from agent_with_memory import ForgottenError

STATIC = Path(__file__).parent / "static"
FILES = {"/": "index.html"} | {f"/{n}": n for n in ("page.css", "page.js", "archivo.woff2")}
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src data:; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}
# What the page may call of `Demo`, with the body of its request as the arguments.
ACTIONS = ("extract", "correct", "restore", "preview", "forget", "start_over")
EXPECTED = (AskedFailure, ValueError, ForgottenError, TimeoutError, PyMongoError)
REFUSED = {"error": "Other websites cannot ask this demo. Other programs of this computer can."}
NOTHING = {"error": "There is nothing here."}


class Server(ThreadingHTTPServer):
    def __init__(self, demo: Demo, port: int) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.demo = demo
        # Any other name could be one that another site has pointed at this computer.
        self.hosts = {f"{name}:{self.server_port}" for name in ("127.0.0.1", "localhost")}


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, format: str, *args: Any) -> None: ...

    def do_GET(self) -> None:
        if self.headers.get("Host") not in self.server.hosts:
            self.answer(403, REFUSED)
        elif self.path in FILES:
            file = STATIC / FILES[self.path]
            self.send(200, f"{TYPES[file.suffix]}; charset=utf-8")
            self.wfile.write(file.read_bytes())
        elif self.path == "/api/state":
            self.act(self.server.demo.state)
        else:
            self.answer(404, NOTHING)

    def do_POST(self) -> None:
        host = self.headers.get("Host")
        # A browser names the page that a POST comes from, and JSON cannot be sent by a form.
        if (
            host not in self.server.hosts
            or self.headers.get("Origin") != f"http://{host}"
            or self.headers.get_content_type() != "application/json"
        ):
            self.answer(403, REFUSED)
            return
        action = self.path.removeprefix("/api/").replace("-", "_")
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if action == "turn":
                self.turn(**body)
            elif action in ACTIONS:
                # `extract` asks the model, which can take long, and guards its message itself.
                call = getattr(self.server.demo, action)
                self.act(lambda: call(**body), locked=action != "extract")
            else:
                self.answer(404, NOTHING)
        except (ValueError, TypeError, KeyError, AttributeError):
            self.answer(400, {"error": "That request was not understood."})

    def turn(self, conversation: str, id: str, text: str, fail: str = "") -> None:
        # Read to its end whoever is listening: a turn does not end with its page.
        self.send(200, "application/x-ndjson")
        try:
            for step in self.server.demo.turn(conversation, id, text.strip(), fail):
                self.line({"step": step})
        except EXPECTED + self.server.demo.talker.errors as error:
            self.line({"error": _said(error, self.server.demo.talker)})

    def line(self, data: object) -> None:
        try:
            self.wfile.write(json.dumps(data).encode() + b"\n")
            self.wfile.flush()
        except OSError:
            pass  # The page was closed or reloaded.

    def act(self, action: Callable[[], object], locked: bool = True) -> None:
        try:
            with self.server.demo.lock if locked else nullcontext():
                result = action()
            self.answer(200, result)
        except EXPECTED + self.server.demo.talker.errors as error:
            status = 503 if isinstance(error, PyMongoError) else 400
            self.answer(status, {"error": _said(error, self.server.demo.talker)})

    def answer(self, status: int, data: object) -> None:
        self.send(status, "application/json")
        self.line(data)

    def send(self, status: int, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()


def _said(error: BaseException, talker: Talker) -> str:
    if sentence := talker.said(error):
        return sentence
    if isinstance(error, AskedFailure):
        return "You asked for this failure. The message is kept."
    if isinstance(error, PyMongoError):
        # Docker gives a restarted container a new port, which only a new start finds.
        return "MongoDB did not answer. Is it running? If it is, stop the demo and start it again."
    if str(error).startswith("User "):  # The package names the user and the id, for a developer.
        return "That fact has changed meanwhile. Look again."
    return str(error)

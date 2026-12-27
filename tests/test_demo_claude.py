"""`demo --claude` and `--atlas`: the command, the page's server and the real client of Anthropic,
with a stand-in on this computer where Anthropic's API would be."""

import json
import logging
import os
import runpy
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest
from actions import Demo
from anthropic import Anthropic, DefaultHttpxClient
from claude_stand_in import Answer, Fail, Payload, Reply, StandIn, answers, said, stand_in, thought
from conftest import MONGODB_URI, Document, weather
from models import claude
from pymongo.database import Database
from pymongo.errors import (
    ConfigurationError,
    OperationFailure,
    ServerSelectionTimeoutError,
)
from test_demo import Page
from web import Server

from agent_with_memory import Memory

DEMO = Path(__file__).parents[1] / "demo"
KEY = "made-up-key"
CLAUDE_SAYS = "Anthropic's own words about it"
OSLO = "I live in Oslo."


def extracts(request: Payload) -> Reply:
    """The extractor gets one fact for a message that begins with "I"."""
    if "format" not in request.get("output_config", {}):
        return answers(request)
    message = json.loads(request["messages"][-1]["content"])["message"]
    states = message.startswith(("I ", "At home"))
    facts = [{"text": message, "replaces": []}] if states else []
    return Reply([thought(), said(json.dumps({"facts": facts}))])


def replies(content: list[Payload], stop_reason: str) -> Answer:
    """The reply to chat is as given. The extractor finds nothing."""

    def answer(request: Payload) -> Reply:
        chat = "format" not in request.get("output_config", {})
        return Reply(content, stop_reason) if chat else extracts(request)

    return answer


class Command:
    """`demo/__main__.py`, with the test's database where its own MongoDB would be."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, clients: dict[str, Any]) -> None:
        self.globals = runpy.run_path(str(DEMO / "__main__.py"), run_name="demo_command")[
            "main"
        ].__globals__
        self.monkeypatch = monkeypatch
        self.opened: list[str] = []
        self.started = 0
        monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
        self.patch("MongoClient", self.client(clients))
        self.patch("start_mongodb", self.start_mongodb)

    def patch(self, name: str, value: Any) -> None:
        self.monkeypatch.setitem(self.globals, name, value)

    def client(self, clients: dict[str, Any]) -> Any:
        opened = self.opened

        class Client:
            def __class_getitem__(cls, item: object) -> Callable[..., dict[str, Any]]:
                def open_(uri: str, **options: object) -> dict[str, Any]:
                    opened.append(uri)
                    return clients

                return open_

        return Client

    def start_mongodb(self) -> str:
        self.started += 1
        return MONGODB_URI

    def run(self, visit: Callable[[Page], None], *arguments: str, **anthropic: str) -> None:
        def listen(demo: Demo, port: int) -> Server:
            server = Server(demo, 0)
            serve = server.serve_forever

            def while_the_test_visits() -> None:
                thread = Thread(target=serve, kwargs={"poll_interval": 0.01})
                thread.start()
                try:
                    visit(Page(server.server_port))
                finally:
                    server.shutdown()
                    thread.join()
                    server.server_close()

            self.monkeypatch.setattr(server, "serve_forever", while_the_test_visits)
            return server

        self.patch("listen", listen)
        self.globals["main"](arguments, **anthropic)


@pytest.fixture
def command(db: Database[Document], monkeypatch: pytest.MonkeyPatch) -> Command:
    # Only the name of Claude's data is there, so no other database can be opened.
    return Command(monkeypatch, {"agent_with_memory_claude": db})


def chatting(command: Command, server: StandIn, visit: Callable[[Page], None]) -> None:
    command.run(visit, "--claude", url=server.url)


def turn(page: Page) -> Any:
    return page.state()["turns"][-1]


def test_a_conversation_with_claude(command: Command) -> None:
    command.patch("Demo", partial(Demo, tools=[weather]))  # The demo's agent has no tool.

    def visit(page: Page) -> None:
        assert page.reply(OSLO) == "Noted."
        assert page.facts() == [OSLO]
        assert page.reply("Look up the weather, then answer.") == "Noted."
        assert turn(page)["sent"][0]["text"] == OSLO
        assert not turn(page)["stopped"]

    with stand_in(extracts) as server:
        chatting(command, server, visit)

    assert server.refused == []
    chat = [r for r in server.requests if r["model"] == "claude-sonnet-5-6"]
    extractor = [r for r in server.requests if r["model"] == "claude-haiku-5-5"]
    assert (len(chat), len(extractor)) == (3, 2)
    assert all(r["stream"] for r in chat) and not any(r.get("stream") for r in extractor)
    for request in server.requests:
        assert request["max_tokens"] == 4000
        assert request["thinking"] == {"type": "adaptive"}
        assert request["output_config"]["effort"] == "low"
        assert not {"temperature", "top_p", "top_k"} & request.keys()
    # The tool's result went back with the thinking that asked for the tool, and its signature.
    before, result = chat[-1]["messages"][-2:]
    assert [block["type"] for block in before["content"]] == ["thinking", "tool_use"]
    assert before["content"][0]["signature"]
    assert result["content"][0]["content"] == "TOOL RESULT"
    assert {headers["authorization"] for headers in server.headers} == {f"Bearer {KEY}"}


def test_the_page_of_claude_says_where_the_words_go(command: Command) -> None:
    def visit(page: Page) -> None:
        state = page.state()
        assert "go to Anthropic and cost you money" in state["notice"]
        assert "Search by words. Search by meaning needs Atlas." in state["notice"]
        assert "scripted" not in state["notice"]
        assert (state["rule"], state["suggestions"]) == ("", [])
        assert "Anthropic has received" in state["out_of_reach"]
        assert "real model" not in state["out_of_reach"]
        # The sentence that the script saves wrongly is like any other.
        page.say("At home we eat vegetarian, but I eat fish.")
        page.say(OSLO)
        assert [fact["wrong"] for fact in page.state()["facts"]] == [False, False]

    with stand_in(extracts) as server:
        chatting(command, server, visit)


@pytest.mark.parametrize(
    ("status", "type_", "in_stream", "sentence", "tries"),
    [
        (401, "authentication_error", False, "did not accept the API key", 1),
        (400, "invalid_request_error", False, "refused the request, or a spend limit is", 1),
        (402, "billing_error", False, "could not bill your account", 1),
        (429, "rate_limit_error", False, "reached a rate limit or a spend limit", 1),
        (529, "overloaded_error", False, "is overloaded", 1),
        (529, "overloaded_error", True, "is overloaded", 1),
        (500, "api_error", False, "answered with an error 500.", 1),
        (500, "api_error", True, "answered with an error (api_error).", 1),
    ],
    ids=["401", "400", "402", "429", "529", "529 in the stream", "500", "500 in the stream"],
)
def test_an_error_of_anthropic_is_one_sentence_of_ours_and_theirs_on_the_page_only(
    command: Command,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    status: int,
    type_: str,
    in_stream: bool,
    sentence: str,
    tries: int,
) -> None:
    def visit(page: Page) -> None:
        errors = [line["error"] for line in page.say(OSLO) if "error" in line]

        assert len(errors) == 1
        assert sentence in errors[0] and f"Anthropic says: {CLAUDE_SAYS}" in errors[0]
        assert (turn(page)["reply"], turn(page)["failed"]) == (None, True)

    with stand_in(lambda request: Fail(status, type_, CLAUDE_SAYS, in_stream)) as server:
        chatting(command, server, visit)

    assert len(server.requests) == tries
    print("printed")  # So that the scan below is shown to find what is printed and logged.
    logging.getLogger("anthropic").warning("logged")
    terminal = capsys.readouterr()
    seen = terminal.out + terminal.err + caplog.text
    assert "printed" in seen and "logged" in seen
    assert CLAUDE_SAYS not in seen and KEY not in seen


def test_anthropic_that_cannot_be_reached_is_said(command: Command) -> None:
    def visit(page: Page) -> None:
        errors = [line["error"] for line in page.say(OSLO) if "error" in line]

        assert errors == ["Anthropic could not be reached, or did not answer in time."]
        assert turn(page)["failed"]

    command.run(visit, "--claude", url="http://127.0.0.1:1")


@pytest.mark.parametrize(
    ("status", "type_", "sentence"),
    [
        (400, "invalid_request_error", "refused the request, or a spend limit is"),
        (401, "authentication_error", "did not accept the API key"),
        (429, "rate_limit_error", "a rate limit or a spend limit"),
        (529, "overloaded_error", "is overloaded"),
        (500, "api_error", "could not be asked for facts"),
    ],
)
def test_a_fact_whose_saving_anthropic_refused_can_be_saved_again(
    command: Command,
    capsys: pytest.CaptureFixture[str],
    status: int,
    type_: str,
    sentence: str,
) -> None:
    refusing = True

    def answer(request: Payload) -> Reply | Fail:
        if refusing and "format" in request.get("output_config", {}):
            return Fail(status, type_, CLAUDE_SAYS)
        return extracts(request)

    def visit(page: Page) -> None:
        nonlocal refusing
        page.say(OSLO)
        assert turn(page)["not_saved"]
        answered, _, body = page.request("POST", "/api/extract", {"id": turn(page)["id"]})
        assert (answered, sentence in body) == (400, True), body
        assert "Error" not in body
        refusing = False
        page.post("extract", id=turn(page)["id"])
        assert page.facts() == [OSLO]

    with stand_in(answer) as server:
        chatting(command, server, visit)

    assert "Traceback" not in capsys.readouterr().err


def test_the_page_is_read_while_a_fact_is_saved_again(command: Command) -> None:
    saving, let_go = Event(), Event()
    tries = 0

    def answer(request: Payload) -> Reply | Fail:
        nonlocal tries
        if "format" in request.get("output_config", {}):
            tries += 1
            if tries == 1:
                return Fail(429, "rate_limit_error", CLAUDE_SAYS)
            saving.set()
            assert let_go.wait(20)
        return extracts(request)

    def visit(page: Page) -> None:
        page.say(OSLO)
        again = Thread(target=page.post, args=("extract",), kwargs={"id": turn(page)["id"]})
        again.start()
        assert saving.wait(10)
        read = Thread(target=page.state)
        read.start()
        read.join(5)
        waited = read.is_alive()
        let_go.set()
        again.join()
        read.join()
        assert not waited, "the page waited for Claude"
        assert page.facts() == [OSLO]

    with stand_in(answer) as server:
        chatting(command, server, visit)


@pytest.mark.parametrize(
    ("content", "stop_reason", "sentence"),
    [
        ([], "refusal", "Claude refused to answer. Your message is kept."),
        ([thought()], "max_tokens", "cut off before it answered. Your message is kept."),
    ],
    ids=["a refusal", "cut off while thinking"],
)
def test_a_turn_without_a_reply_is_not_shown_as_answered(
    command: Command, content: list[Payload], stop_reason: str, sentence: str
) -> None:
    server_answers = replies(content, stop_reason)

    def visit(page: Page) -> None:
        page.say(OSLO, id="m1")

        assert (turn(page)["reply"], turn(page)["failed"]) == (None, True)
        assert sentence in turn(page)["stopped"]
        server.answer = extracts
        page.say(OSLO, id="m1")  # Try again.
        assert (turn(page)["reply"], turn(page)["stopped"]) == ("Noted.", None)
        server.answer = server_answers
        page.say("I have a cat.", id="m2")
        assert list(command_db["stopped"].find())
        page.post("start_over")
        assert command_db.list_collection_names() and not list(command_db["stopped"].find())

    command_db = command.globals["MongoClient"][str]("")["agent_with_memory_claude"]
    with stand_in(server_answers) as server:
        chatting(command, server, visit)


@pytest.mark.parametrize(
    ("stop_reason", "mark"),
    [
        (
            "refusal",
            "Claude stopped here: it refused halfway. "
            "It may go on refusing in this conversation, so start a new one.",
        ),
        ("max_tokens", "Claude stopped here."),
    ],
)
def test_a_reply_that_claude_stopped_is_marked(
    command: Command, stop_reason: str, mark: str
) -> None:
    def visit(page: Page) -> None:
        page.say(OSLO)

        assert turn(page)["reply"] == "Half an ans"
        assert (turn(page)["stopped"], turn(page)["failed"]) == (mark, False)

    with stand_in(replies([thought(), said("Half an ans")], stop_reason)) as server:
        chatting(command, server, visit)


def test_nothing_in_the_environment_takes_the_words_elsewhere(
    command: Command, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_URL", "ANTHROPIC_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another-token")
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    others = "Authorization: Bearer someone-elses\nX-Api-Key: someone-elses\nX-Gateway: secret"
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", others)
    # As `ANTHROPIC_LOG=debug` leaves the loggers.
    for logger in ("anthropic", "httpx2"):
        caplog.set_level(logging.DEBUG, logger=logger)

    with stand_in() as probe:  # A client that is left alone logs the words: the scan finds them.
        http = DefaultHttpxClient(trust_env=False)
        alone = Anthropic(api_key=KEY, base_url=probe.url, http_client=http)
        hello: Any = [{"role": "user", "content": OSLO}]
        alone.messages.create(model="claude-haiku-5-5", max_tokens=10, messages=hello)
    assert OSLO in caplog.text
    caplog.clear()

    def visit(page: Page) -> None:
        assert page.reply(OSLO) == "Noted."

    with stand_in(extracts) as server:
        chatting(command, server, visit)

    assert not any({"x-api-key", "x-gateway"} & headers.keys() for headers in server.headers)
    assert {headers["authorization"] for headers in server.headers} == {f"Bearer {KEY}"}
    assert OSLO not in caplog.text


def test_claude_is_asked_at_anthropics_own_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.example")
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")

    chat, _ = claude(KEY).models("", 0)
    client = chat.client  # type: ignore[attr-defined]

    assert str(client.base_url) == "https://api.anthropic.com"
    assert (client.timeout, client.max_retries) == (30, 0)
    assert client._open_telemetry["traces"]["enabled"] is False


@pytest.mark.parametrize(
    ("flag", "name"), [("--claude", "ANTHROPIC_API_KEY"), ("--atlas", "MONGODB_URI")]
)
def test_what_is_missing_ends_the_command_before_docker_starts(
    command: Command, monkeypatch: pytest.MonkeyPatch, flag: str, name: str
) -> None:
    monkeypatch.delenv(name, raising=False)

    with pytest.raises(SystemExit) as stop:
        command.run(lambda page: None, flag)

    assert str(stop.value) == f"{flag} needs {name} in the environment. Nothing was started."
    assert (command.started, command.opened) == (0, [])


def test_without_the_packages_for_claude_it_says_how_to_get_them(
    command: Command, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "models", None)

    with pytest.raises(SystemExit, match="uv run --no-dev --group claude demo --claude"):
        command.run(lambda page: None, "--claude")

    assert command.started == 0


def atlas(command: Command, monkeypatch: pytest.MonkeyPatch, uri: str) -> list[Any]:
    """`--atlas` with the test's database, which cannot make vectors: what `Memory` was given."""
    monkeypatch.setenv("MONGODB_URI", uri)
    given: list[Any] = []

    def memory(collection: Any, embeddings: Any) -> Memory:
        given.append(embeddings)
        return Memory(collection)

    command.patch("Memory", memory)
    return given


def test_with_atlas_search_by_meaning_is_on_and_the_address_is_said_without_the_password(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = Command(monkeypatch, {"agent_with_memory_demo": db})
    uri = "mongodb://someone:se%40cr#t@cluster0.example.net/app?appName=x"
    given = atlas(command, monkeypatch, uri)
    seen: list[Any] = []

    command.run(lambda page: seen.append(page.state()), "--atlas")

    out = capsys.readouterr().out
    assert "database agent_with_memory_demo at cluster0.example.net." in out
    assert "someone" not in out and "cr#t" not in out and "docker" not in out
    assert (command.opened, given, command.started) == ([uri], ["voyage-4"], 0)
    notice = seen[0]["notice"]
    assert "in your Atlas" in notice and "cost you money" in notice
    assert "messages, the replies and the facts are stored" in notice
    assert "each message once you have more than 20 facts" in notice
    assert "Search by meaning needs Atlas" not in seen[0]["notice"]
    assert "Voyage AI has received" in seen[0]["out_of_reach"]


@pytest.mark.parametrize(
    ("uri", "sentence"),
    [
        ("mongodb://someone:secret@127.0.0.1:1/", "Cannot reach the database at 127.0.0.1:1."),
        ("mongodb://someone:secret@[::1/", "refused the demo"),
    ],
    ids=["not there", "not an address"],
)
def test_a_database_that_cannot_be_reached_is_named_in_plain_words(
    monkeypatch: pytest.MonkeyPatch, uri: str, sentence: str
) -> None:
    command = runpy.run_path(str(DEMO / "__main__.py"), run_name="demo_command")
    monkeypatch.setenv("MONGODB_URI", uri)

    def serve(demo: Demo, port: int) -> Server:
        raise AssertionError("it went on to serve")  # And would never end.

    monkeypatch.setitem(command["main"].__globals__, "listen", serve)

    with pytest.raises(SystemExit) as stop:
        command["main"](["--atlas"])

    assert sentence in str(stop.value) and "secret" not in str(stop.value)


@pytest.mark.parametrize(
    "uri", ["mongodb+srv://someone:secret", "mongodb://someone:1234", "mongodb://db.example"]
)
def test_an_address_that_may_hold_a_password_is_not_shown(
    db: Database[Document],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    uri: str,
) -> None:
    command = Command(monkeypatch, {"agent_with_memory_demo": db})
    atlas(command, monkeypatch, uri)

    command.run(lambda page: None, "--atlas")

    out = capsys.readouterr().out
    assert "database agent_with_memory_demo at your MONGODB_URI." in out
    assert "secret" not in out and "1234" not in out


@pytest.mark.parametrize(
    ("error", "sentence"),
    [
        (ConfigurationError("secret"), "Cannot use the address of the database at db.example."),
        (OperationFailure("secret", 8000), "how many search indexes your cluster allows"),
    ],
    ids=["no such name", "refused"],
)
def test_the_drivers_own_words_of_an_error_are_not_shown(
    command: Command, monkeypatch: pytest.MonkeyPatch, error: Exception, sentence: str
) -> None:
    def fail(self: Memory) -> None:
        raise error

    monkeypatch.setattr(Memory, "create_indexes", fail)
    monkeypatch.setenv("MONGODB_URI", "mongodb+srv://someone:pw@db.example")

    with pytest.raises(SystemExit) as stop:
        command.run(lambda page: None, "--atlas", "--claude")

    assert sentence in str(stop.value) and "secret" not in str(stop.value)


def test_a_lost_atlas_is_not_said_to_be_a_container(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    command = Command(monkeypatch, {"agent_with_memory_demo": db})
    atlas(command, monkeypatch, "mongodb://someone:pw@db.example")

    def lost(*arguments: object) -> None:
        raise ServerSelectionTimeoutError("secret")

    def visit(page: Page) -> None:
        monkeypatch.setattr(Memory, "current_facts", lost)
        status, _, body = page.request("GET", "/api/state")
        assert status == 503
        assert "MongoDB did not answer. Is it running?" in body
        assert "container" not in body and "secret" not in body

    command.run(visit, "--atlas")


def test_an_index_that_is_not_ready_is_named_in_plain_words(
    command: Command, monkeypatch: pytest.MonkeyPatch
) -> None:
    def late(self: Memory) -> None:
        raise TimeoutError("Not ready after 120 seconds, still building: memory_text")

    monkeypatch.setattr(Memory, "create_indexes", late)

    with pytest.raises(SystemExit, match=r"search indexes are not ready.*memory_text"):
        command.run(lambda page: None, "--claude")


def test_a_key_that_is_not_asked_for_is_still_not_read(
    command: Command, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VOYAGE_API_KEY", "made-up")
    monkeypatch.setitem(os.environ, "MONGODB_URI", "mongodb://db.example")

    command.run(lambda page: None, "--claude")

    assert "Ignored: MONGODB_URI, VOYAGE_API_KEY\n" in capsys.readouterr().out
    assert command.opened == [MONGODB_URI]

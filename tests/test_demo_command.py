"""`uv run demo`, without Docker: what it takes from the environment, and what it says."""

import os
import runpy
import socket
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

DEMO = Path(__file__).parents[1] / "demo"
command: dict[str, Any] = runpy.run_path(str(DEMO / "__main__.py"), run_name="demo_command")


def test_the_keys_and_the_address_in_the_environment_are_named_and_not_read() -> None:
    environment = {"ANTHROPIC_API_KEY": "x", "MONGODB_URI": "y", "VOYAGE_API_KEY": "z", "HOME": "/"}

    assert command["ignored"](environment) == ("ANTHROPIC_API_KEY", "MONGODB_URI", "VOYAGE_API_KEY")


def test_the_address_of_mongodb_is_dockers_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MONGODB_URI", "mongodb://db.example:27017")
    ran: list[list[str]] = []

    def docker(arguments: list[str], **options: Any) -> Any:
        ran.append(arguments)
        return type("Done", (), {"returncode": 0, "stdout": "127.0.0.1:49153\n"})

    monkeypatch.setattr("subprocess.run", docker)

    assert command["start_mongodb"]() == "mongodb://127.0.0.1:49153/?directConnection=true"
    assert all("agent-with-memory-demo" in arguments for arguments in ran)


def test_without_docker_it_says_so_in_one_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(os.environ, "PATH", "")

    with pytest.raises(SystemExit) as stop:
        command["start_mongodb"]()

    assert str(stop.value).startswith("The demo needs Docker")


def test_a_free_port_is_taken_if_the_fixed_one_is_not() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        fixed = taken.getsockname()[1]

        server = command["listen"](None, fixed)

        assert server.server_port not in (0, fixed)
        server.server_close()


def test_mongodbs_port_is_open_to_this_computer_only() -> None:
    assert '- "127.0.0.1::27017"' in (DEMO / "compose.yaml").read_text()


class Stopped(Exception):
    pass


def test_mongodb_is_given_five_seconds_to_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: dict[str, Any] = {}

    class Client:
        def __class_getitem__(cls, _: object) -> type:
            return cls

        def __init__(self, uri: str, **options: Any) -> None:
            asked.update(options)
            raise Stopped

    monkeypatch.setitem(command["main"].__globals__, "MongoClient", Client)
    monkeypatch.setitem(command["main"].__globals__, "start_mongodb", lambda: "mongodb://x")

    with pytest.raises(Stopped):
        command["main"]()

    assert asked["timeoutMS"] == 5000


@pytest.mark.parametrize("why", [KeyboardInterrupt, Stopped])
def test_whatever_ends_it_the_line_that_removes_the_container_is_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], why: type[BaseException]
) -> None:
    def start() -> str:
        raise why

    monkeypatch.setitem(command["main"].__globals__, "start_mongodb", start)

    try:
        with pytest.raises(why) if why is Stopped else nullcontext():
            command["main"]()
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C was not answered")  # Or pytest takes it for its own.

    said = capsys.readouterr().out
    assert "If MongoDB's container was made, it is still there." in said
    assert "docker compose -p agent-with-memory-demo down -v" in said

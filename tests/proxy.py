"""A MongoDB that hangs or drops the connection, for some commands: a real connection does it."""

import socket
from contextlib import suppress
from threading import Event, Thread
from types import TracebackType
from typing import Self

from conftest import MONGODB_URI
from pymongo.uri_parser import parse_uri

HANG_SECONDS = 10  # Longer than any test should take, so that a test which waits for it fails.


class Proxy:
    """Passes everything on to MongoDB, until `fail` names what it no longer does.

    Then a connection that sends a command with these bytes in it hangs, or is cut.
    """

    def __init__(self) -> None:
        [self._server] = parse_uri(MONGODB_URI)["nodelist"]
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.uri = f"mongodb://127.0.0.1:{self._listener.getsockname()[1]}/?directConnection=true"
        self.failed = 0
        self._trigger: bytes | None = None
        self._cut = self._once = False
        self._over = Event()

    def fail(self, trigger: bytes, *, cut: bool = False, once: bool = False) -> None:
        self._trigger, self._cut, self._once = trigger, cut, once

    def __enter__(self) -> Self:
        Thread(target=self._accept, daemon=True).start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        at: TracebackType | None,
    ) -> None:
        self._over.set()
        self._listener.close()

    def _accept(self) -> None:
        with suppress(OSError):
            while True:
                client, _ = self._listener.accept()
                server = socket.create_connection(self._server)
                Thread(target=self._pass_on, args=(client, server, True), daemon=True).start()
                Thread(target=self._pass_on, args=(server, client, False), daemon=True).start()

    def _pass_on(self, source: socket.socket, target: socket.socket, commands: bool) -> None:
        with suppress(OSError), source, target:
            while data := source.recv(65536):
                if commands and self._trigger is not None and self._trigger in data:
                    self.failed += 1
                    if self._once:
                        self._trigger = None
                    if not self._cut:
                        self._over.wait(HANG_SECONDS)
                    target.shutdown(socket.SHUT_RDWR)
                    source.shutdown(socket.SHUT_RDWR)
                    return
                target.sendall(data)

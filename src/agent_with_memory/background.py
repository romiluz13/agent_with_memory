"""`Background`: threads that do work after a reply has been given."""

import logging
from collections.abc import Callable
from queue import SimpleQueue
from threading import Condition, Thread

logger = logging.getLogger(__name__)


class Background:
    """Daemon threads with a queue each, started at the first job.

    All jobs of a user go to one thread, so they are done one after another, in their order.
    Daemon threads, so that a job which hangs does not keep the process from exiting.
    """

    def __init__(self, threads: int) -> None:
        self._threads = threads
        self._queues: list[SimpleQueue[Callable[[], object]]] = []
        self._pending = 0
        self._changed = Condition()

    def add(self, user: str, job: Callable[[], object]) -> None:
        with self._changed:
            if not self._queues:
                self._queues = [SimpleQueue() for _ in range(self._threads)]
                for queue in self._queues:
                    Thread(target=self._work, args=(queue,), daemon=True).start()
            self._pending += 1
        self._queues[hash(user) % self._threads].put(job)

    def wait(self, timeout: float | None) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: not self._pending, timeout)

    def _work(self, queue: SimpleQueue[Callable[[], object]]) -> None:
        while True:
            job = queue.get()
            try:
                job()
            except BaseException as error:  # Or the thread ends, and `wait` never returns.
                # Only the type: the rest may hold the user's words.
                logger.warning("Work in the background failed (%s)", type(error).__name__)
            finally:
                del job  # It holds a turn, which an idle thread must not keep.
                with self._changed:
                    self._pending -= 1
                    self._changed.notify_all()

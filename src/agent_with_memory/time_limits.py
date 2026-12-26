"""How long a call may take before it gives up, with an error that says what to do."""

from collections.abc import Iterator
from contextlib import contextmanager

import pymongo
from pymongo.errors import PyMongoError

# In seconds. A call of a turn waits this long for another process that writes for the same user.
PATIENCE = 5
# In seconds. A forget of a long history takes longer than that, and MongoDB ends every transaction
# after 60.
LONGEST_FORGET = 50
# In seconds. All that one search does in MongoDB. After it the turn goes on without.
SEARCH_PATIENCE = 3


@contextmanager
def patience() -> Iterator[None]:
    advice = (
        "Try again in a minute: if something was being forgotten, or a process was killed while it "
        "wrote for this user, that is over then."
    )
    with _within(PATIENCE, advice):
        yield


@contextmanager
def search_patience() -> Iterator[None]:
    """A MongoDB call in the block raises when the time for all of them is over."""
    with pymongo.timeout(SEARCH_PATIENCE):
        yield


@contextmanager
def longest_forget() -> Iterator[None]:
    advice = (
        "It deletes all of it or nothing, so look whether it is still there, and try again. If the "
        'history is too long for that, keep more of the replies: with "all" it is fastest.'
    )
    with _within(LONGEST_FORGET, advice):
        yield


@contextmanager
def _within(seconds: float, advice: str) -> Iterator[None]:
    """Give up after so many seconds. The advice goes into the error."""
    try:
        with pymongo.timeout(seconds):
            yield
    except PyMongoError as error:
        if not error.timeout:
            raise
        raise TimeoutError(
            f"MongoDB did not finish within {seconds} seconds. {advice} ({error})"
        ) from error

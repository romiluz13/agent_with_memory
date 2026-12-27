"""The ids of LangGraph threads. Each names its user and conversation, and `owner` reads them back.

MongoDB has a thread under this id with the user's thread key after it.
"""

import json
from typing import Any


def named(name: str, what: str = "user") -> str:
    """The name, if it is one. MongoDB takes a dictionary for a condition that may fit everyone."""
    if isinstance(name, str) and name:
        return name
    raise ValueError(f"Memory needs a {what}, a non-empty string.")


def make_thread_id(user: str, conversation: str) -> str:
    """JSON quotes both names, so no two pairs share an id, whatever characters they contain."""
    return json.dumps([named(user), named(conversation, "conversation")])


def owner(thread_id: str | None) -> tuple[str, str]:
    """The user and conversation behind a thread id. Refuses an id `make_thread_id` did not make."""
    try:
        user, conversation = json.loads(thread_id or "")
        # Encoded again, because other JSON could name the same pair with a different thread.
        if make_thread_id(user, conversation) == thread_id:
            return user, conversation
    except (TypeError, ValueError):
        pass
    raise ValueError(
        f"Thread id {thread_id!r} was not made by Memory. "
        "Call the agent with memory.config(user, conversation)."
    )


def own_id(stored_id: str) -> str:
    """The thread id without the thread key after it."""
    return stored_id[: stored_id.rindex("]") + 1]


def threads_of(user: str) -> dict[str, Any]:
    """Matches all the threads of a user, whatever their conversation and thread key."""
    begins = json.dumps([user]).removesuffix("]") + ", "
    # What follows is a quoted name, and a quotation mark sorts before "~".
    return {"thread_id": {"$gte": begins, "$lt": begins + "~"}}

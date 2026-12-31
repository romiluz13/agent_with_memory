"""What the collection holds, as the rest of the package and its callers see it."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

type Document = dict[str, Any]

# Which searches answered. "unused" means that there was nothing to search for, or that all the
# facts were sent.
Searched = Literal["hybrid", "text", "vector", "unavailable", "unused"]


@dataclass(frozen=True)
class Seen:
    """A fact that was sent with a message, and why: its place among the newest or the found."""

    id: str
    newest: int | None
    found: int | None


@dataclass(frozen=True)
class Receipt:
    """What recall chose for one message, in the order it was sent. It holds no text.

    `search` tells "nothing matched" from "search was not available", and `message_search` does the
    same for `messages`, the ids of the past messages that were sent.
    """

    search: Searched
    facts: tuple[Seen, ...]
    messages: tuple[str, ...] = ()
    message_search: Searched = "unused"


@dataclass(frozen=True)
class Event:
    """One message as it was said. Its id is the LangChain message id.

    A correction is one too. It belongs to no conversation and has no reply.
    """

    id: str
    conversation: str | None
    role: Literal["user", "assistant"]
    text: str
    time: datetime
    # Of a user's message: true until its facts are stored, so also while its turn waits or runs.
    extraction_failed: bool
    # The reply's id, also after that reply was forgotten. None for a reply, and for a message whose
    # turn failed or still runs, and for a correction.
    answered_by: str | None
    receipt: Receipt | None  # None for a reply, and for a message that recall has not reached.


@dataclass(frozen=True)
class Change:
    """One change to a fact: a newer fact replaced it, or the user restored it."""

    time: datetime
    replaced_by: str | None  # The newer fact's id. None means the user restored this one.


@dataclass(frozen=True)
class Fact:
    """One statement about one user, and the event it came from. `time` is when it was said."""

    id: str
    text: str
    source: str
    time: datetime
    current: bool
    changes: tuple[Change, ...]


@dataclass(frozen=True)
class Recalled:
    """One memory of a receipt, read back: the fact and the message that it came from.

    Both are None if the fact has been deleted since. `seen` still has its id and place.
    """

    seen: Seen
    fact: Fact | None
    source: Event | None


@dataclass(frozen=True)
class NewFact:
    """A fact to store. `replaces` holds the ids of the current facts that it makes untrue."""

    text: str
    replaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Checked here because a language model fills these in, whatever the types say.
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("A fact needs a text.")
        if not isinstance(self.replaces, tuple) or not all(
            isinstance(fact_id, str) for fact_id in self.replaces
        ):
            raise ValueError(f"`replaces` must be a tuple of fact ids, not {self.replaces!r}.")


def to_event(document: Document) -> Event:
    receipt = document.get("receipt")
    if receipt:
        # Field by field, here and below, because a later version may add one.
        facts = tuple(Seen(s["id"], s["newest"], s["found"]) for s in receipt["facts"])
        past = tuple(receipt.get("messages", ())), receipt.get("message_search", "unused")
        receipt = Receipt(receipt["search"], facts, *past)
    return Event(
        id=document["_id"],
        conversation=document["conversation"],
        role=document["role"],
        text=document["text"],
        time=document["time"],
        extraction_failed=document.get("extraction_failed", False),
        answered_by=document.get("answered_by"),
        receipt=receipt,
    )


def to_fact(document: Document) -> Fact:
    return Fact(
        id=document["_id"],
        text=document["statement"],
        source=document["source"],
        time=document["time"],
        current=document["current"],
        changes=tuple(Change(c["time"], c["replaced_by"]) for c in document["changes"]),
    )

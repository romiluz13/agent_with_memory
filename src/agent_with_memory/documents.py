"""What the collection holds, as the rest of the package and its callers see it."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from agent_with_memory.search import Searched

Mode = Literal["none", "log", "facts"]


@dataclass(frozen=True)
class Seen:
    """A memory that was sent with a message, and why: its place among the newest or the found."""

    id: str
    newest: int | None
    found: int | None


@dataclass(frozen=True)
class Receipt:
    """What recall chose for one message, in the order it was sent. It holds no text.

    `search` tells "nothing matched" from "search was not available".
    """

    mode: Mode
    search: Searched
    memories: tuple[Seen, ...]


@dataclass(frozen=True)
class Event:
    """One message as it was said. Its id is the LangChain message id."""

    id: str
    conversation: str
    role: Literal["user", "assistant"]
    text: str
    time: datetime
    extraction_failed: bool  # Also true while its facts are being extracted.
    # The reply's id, also after that reply was forgotten. None for a reply, and for a message whose
    # turn failed or still runs.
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


def closed_by(facts: list[str]) -> dict[str, Any]:
    """Matches a fact that is not current because one of these facts was the last to replace it."""
    last = {"$in": [{"$last": "$changes.replaced_by"}, {"$literal": facts}]}
    # The first condition alone would also match an earlier change. It is here for its index.
    return {"changes.replaced_by": {"$in": facts}, "current": False, "$expr": last}


def to_memory(document: dict[str, Any]) -> Fact | Event:
    return to_fact(document) if document["kind"] == "fact" else to_event(document)


def to_event(document: dict[str, Any]) -> Event:
    receipt = document.get("receipt")
    if receipt:
        memories = tuple(Seen(**seen) for seen in receipt["memories"])
        receipt = Receipt(receipt["mode"], receipt["search"], memories)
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


def to_fact(document: dict[str, Any]) -> Fact:
    return Fact(
        id=document["_id"],
        text=document["text"],
        source=document["source"],
        time=document["time"],
        current=document["current"],
        changes=tuple(Change(**change) for change in document["changes"]),
    )

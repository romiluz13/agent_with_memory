"""What goes with a fact when its user deletes it. Only `Memory` uses `Forgetting`."""

import logging
from collections.abc import Callable, Iterable
from collections.abc import Collection as Ids
from dataclasses import dataclass, replace
from typing import Any, Literal

from pymongo import ASCENDING
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from agent_with_memory.documents import Event, Fact, closed_by, to_event, to_fact
from agent_with_memory.saver import ThreadKeys, patience, within

type Document = dict[str, Any]

logger = logging.getLogger(__name__)

# How long a forget may take, in seconds. A long history takes longer than the write of a turn, and
# MongoDB ends every transaction after 60.
PATIENCE = 50
ADVICE = "It deletes all of it or nothing, so look whether it is still there, and try again."


@dataclass(frozen=True)
class MayRepeat:
    """A reply that may repeat what is deleted, and why. The likeliest reason comes first.

    "answers": it answered a message that goes. "sent": the message it answered was sent one of the
    deleted as a memory. "later": something before it in its conversation is one of the other two.
    """

    reply: Event
    asked: tuple[Event, ...]  # The messages it answered, so that a person can tell what it is.
    why: Literal["answers", "sent", "later"]


@dataclass(frozen=True)
class Preview:
    """What deleting a fact takes with it. Show it, then give it to `forget`."""

    fact: Fact
    replaced: tuple[Fact, ...]  # Go too: what the fact replaced, what that replaced, and so on.
    messages: tuple[Event, ...]  # Go too: what the user said that all these facts came from.
    others: tuple[Fact, ...]  # Go too: the other facts from these messages.
    replies: tuple[MayRepeat, ...]  # Go too, apart from those that you name to keep.
    current_again: tuple[Fact, ...]  # Stay: what was replaced by one of `others`.
    same_text: tuple[Fact, ...]  # Stay: other current facts that say the same.
    waiting: tuple[str, ...]  # The conversations with a turn that waits for approval. It ends.


@dataclass(frozen=True)
class Forgotten:
    """What a forget did, as ids. It holds no text, so it can be logged."""

    facts: tuple[str, ...]
    messages: tuple[str, ...]
    replies: tuple[str, ...]
    kept: tuple[str, ...]  # The replies that may repeat it and are still there.


class PreviewChangedError(RuntimeError):
    """More would be deleted than the preview showed, so nothing was. `preview` is a new one."""

    def __init__(self, preview: Preview) -> None:
        super().__init__(
            "More facts or messages belong to this fact now than the preview showed, so nothing "
            "was deleted. Look at the new preview, in this error's `preview`, and forget again."
        )
        self.preview = preview


class Forgetting:
    def __init__(self, collection: Collection[Document], keys: ThreadKeys) -> None:
        self._collection = collection
        self._keys = keys

    def preview(self, user: str, fact_id: str) -> Preview:
        return replace(self._what_goes(user, fact_id), waiting=self._keys.waiting(user))

    def _what_goes(self, user: str, fact_id: str) -> Preview:
        facts = {"kind": "fact", "user": user}
        fact = self._collection.find_one({**facts, "_id": fact_id})
        if fact is None:
            raise ValueError(f"User {user!r} has no fact {fact_id!r}.")
        chain = older = [fact]
        while older := self._find({**facts, **closed_by(_ids(older))}):
            chain = [*chain, *older]
        sources = [fact["source"] for fact in chain]
        messages = self._find({"kind": "event", "user": user, "_id": {"$in": sources}})
        others = self._find({**facts, "source": {"$in": sources}, "_id": {"$nin": _ids(chain)}})
        gone = _ids([*chain, *others])
        stay = {**facts, "_id": {"$nin": gone}}
        return Preview(
            fact=to_fact(fact),
            replaced=_facts(chain[1:]),
            messages=tuple(map(to_event, messages)),
            others=_facts(others),
            replies=self._may_repeat(user, _ids(messages), gone),
            current_again=_facts(self._find({**stay, **closed_by(gone)})),
            same_text=_facts(self._find({**stay, "current": True, "text": fact["text"]})),
            waiting=(),
        )

    def _may_repeat(self, user: str, messages: list[str], gone: list[str]) -> tuple[MayRepeat, ...]:
        """Every reply that had one of these in its request, or a reply that had.

        A conversation knows it from the moment that one was said there, or was sent there as a
        memory. In log mode replies are memories too, so each one found is looked for in turn.
        """
        # All events at once, because one query for each conversation is too slow for thousands.
        found = self._find({"kind": "event", "user": user})
        events = {event["_id"]: event for event in found}
        told = {*messages}  # Messages of the user whose request held one of these.
        may_say = {*messages, *gone}  # What says it, or may.
        size = 0
        while size < len(told) + len(may_say):  # Again, because the clocks of two servers differ.
            size = len(told) + len(may_say)
            holding: set[str] = set()  # The conversations that have held it so far.
            for id, event in events.items():
                if event["role"] == "user":
                    memories = event["receipt"]["memories"] if "receipt" in event else []
                    holds = id in told or not may_say.isdisjoint(seen["id"] for seen in memories)
                    into = told
                else:
                    asked = event["answers"]
                    holds = event["conversation"] in holding or not told.isdisjoint(asked)
                    into = may_say
                if holds:
                    into.add(id)
                    holding.add(event["conversation"])

        def why(reply: Document) -> Literal["answers", "sent", "later"]:
            if not set(messages).isdisjoint(reply["answers"]):
                return "answers"
            return "later" if told.isdisjoint(reply["answers"]) else "sent"

        listed = [
            MayRepeat(
                reply=to_event(event),
                asked=tuple(to_event(events[id]) for id in event["answers"] if id in events),
                why=why(event),
            )
            for id, event in events.items()
            if event["role"] == "assistant" and id in may_say
        ]
        order = ("answers", "sent", "later")
        return tuple(sorted(listed, key=lambda one: (order.index(one.why), one.reply.time)))

    def forget(self, user: str, preview: Preview, keep: Ids[str] | Literal["all"]) -> Forgotten:
        shown = {one.reply.id for one in preview.replies}
        if keep != "all" and (isinstance(keep, str) or not shown.issuperset(keep)):
            raise ValueError('`keep` must be "all", or ids of replies that the preview shows.')
        forgotten = self._delete(user, lambda: self._forget(user, preview, keep))
        try:
            self._keys.clear(user)
        except (PyMongoError, TimeoutError):
            # It is forgotten, and the caller has to know. No one reads the old threads any more.
            logger.warning("Old threads are still stored. The user's next call deletes them.")
        return forgotten

    def _forget(self, user: str, shown: Preview, keep: Ids[str] | Literal["all"]) -> Forgotten:
        now = self._what_goes(user, shown.fact.id)
        facts = _facts_that_go(now)
        # No more messages either: each goes because of a fact that came from it.
        if not facts <= _facts_that_go(shown):
            raise PreviewChangedError(self.preview(user, shown.fact.id))
        messages = {message.id for message in now.messages}
        kept = {one.reply.id for one in now.replies if keep == "all" or one.reply.id in keep}
        replies = {one.reply.id for one in now.replies} - kept
        mine = {"user": user}
        self._collection.update_many(
            {**mine, "_id": {"$in": [fact.id for fact in now.current_again]}},
            {"$set": {"current": True}, "$pop": {"changes": 1}},
        )
        self._collection.delete_many({**mine, "kind": "fact", "_id": {"$in": [*facts]}})
        # Only a marker stays, so that nobody can store the message again by sending it again.
        marker = {"_id": "$_id", "kind": "forgotten", "user": "$user"}
        self._collection.update_many(
            {**mine, "kind": "event", "_id": {"$in": [*messages, *replies]}},
            [{"$replaceWith": marker}],
        )
        self._keys.change(user)
        return Forgotten(tuple(facts), tuple(messages), tuple(replies), tuple(kept))

    def forget_user(self, user: str) -> None:
        def steps() -> None:
            self._collection.delete_many({"user": user})
            self._keys.change(user, leaving=True)

        self._delete(user, steps)
        self._keys.clear(user)

    def _delete[T](self, user: str, steps: Callable[[], T]) -> T:
        def held() -> T:
            # First, unlike in a turn. Otherwise what the user says meanwhile gets in between, and
            # a forget that takes longer than they need for a message would begin again each time.
            self._keys.hold(user)
            return steps()

        with patience():
            self._keys.hold(user)  # If a dead process does, this fails as soon as a turn would.
        with within(PATIENCE, ADVICE):
            return self._keys.transaction(held)

    def _find(self, where: Document) -> list[Document]:
        """The documents, the one that was said first first."""
        return list(self._collection.find(where, {"embedding": 0}).sort("time", ASCENDING))


def _facts_that_go(preview: Preview) -> set[str]:
    return {fact.id for fact in (preview.fact, *preview.replaced, *preview.others)}


def _ids(documents: Iterable[Document]) -> list[str]:
    return [document["_id"] for document in documents]


def _facts(documents: Iterable[Document]) -> tuple[Fact, ...]:
    return tuple(map(to_fact, documents))

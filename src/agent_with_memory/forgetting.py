"""What goes with a fact or a message when its user deletes it. Only `Memory` uses `Forgetting`."""

import logging
from collections.abc import Collection as Ids
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal

from pymongo import ASCENDING, timeout
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from agent_with_memory.documents import Document, Event, Fact, Searched, to_event, to_fact
from agent_with_memory.queries import answered, closed_by
from agent_with_memory.search import CANDIDATES, Query, Search
from agent_with_memory.thread_keys import ThreadKeys
from agent_with_memory.time_limits import LONGEST_FORGET, longest_forget, patience

logger = logging.getLogger(__name__)

# How many similar messages a preview lists, at most.
SIMILAR = 10


@dataclass(frozen=True)
class MayRepeat:
    """A reply that may repeat what is deleted, and why. The likeliest reason comes first.

    "answers": it answered a message that goes. "sent": it, or the message it answered, was sent one
    of the deleted facts or messages. "later": something before it in its conversation is one of the
    other two.
    """

    reply: Event
    asked: tuple[Event, ...]  # The messages it answered, so that a person can tell what it is.
    why: Literal["answers", "sent", "later"]


@dataclass(frozen=True)
class Preview:
    """What deleting a fact or a message takes with it. Show it, then give it to `forget`."""

    id: str  # Of the fact or the message that was asked for.
    fact: Fact | None  # None if a message was asked for that is not a correction.
    replaced: tuple[Fact, ...]  # Go too: what the fact replaced, what that replaced, and so on.
    # Go too: the message that was asked for, or what the user said that all these facts came from.
    messages: tuple[Event, ...]
    others: tuple[Fact, ...]  # Go too: the other facts from these messages.
    replies: tuple[MayRepeat, ...]  # Go too, apart from those that you name to keep.
    current_again: tuple[Fact, ...]  # Stay: replaced by a fact that goes, and not overtaken since.
    same_text: tuple[Fact, ...]  # Stay: other current facts that say the same.
    waiting: tuple[str, ...]  # The conversations with a turn that waits for approval. It ends.
    # With `recall_messages`: up to ten other messages of the user that search finds for what goes,
    # which may say the same. Nothing of them is deleted by itself. `similar_search` says how the
    # search went, so that none found can be told from none searched.
    similar: tuple[Event, ...] = ()
    similar_search: Searched = "unused"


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
            "More facts or messages would go now than the preview showed, so nothing "
            "was deleted. Look at the new preview, in this error's `preview`, and forget again."
        )
        self.preview = preview


class _MoreGoesError(Exception):
    """Ends the transaction of a forget whose preview no longer shows all that would go."""


class Forgetting:
    def __init__(
        self, collection: Collection[Document], keys: ThreadKeys, search: Search | None
    ) -> None:
        self._collection = collection
        self._keys = keys
        self._search = search  # For the similar messages. None without `recall_messages`.

    def preview(self, user: str, asked: str) -> Preview:
        """Outside any transaction, because MongoDB refuses a search in one."""
        goes = self._what_goes(user, asked)
        similar, searched = self._similar(user, goes)
        waiting = self._keys.waiting(user)
        return replace(goes, waiting=waiting, similar=similar, similar_search=searched)

    def _similar(self, user: str, goes: Preview) -> tuple[tuple[Event, ...], Searched]:
        if self._search is None:
            return (), "unused"
        texts = [message.text for message in goes.messages]
        texts += [fact.text for fact in _going(goes)]
        wanted = Query({"kind": "event", "user": user}, CANDIDATES, CANDIDATES)
        [(found, searched)] = self._search.find_each("\n".join(texts), wanted)
        others = {"$in": _ids(found), "$nin": [message.id for message in goes.messages]}
        mine = {"_id": others, "kind": "event", "user": user, "role": "user"}
        with patience():
            stored = {message["_id"]: message for message in self._find(mine)}
        best = [stored[id] for id in _ids(found) if id in stored]
        return tuple(map(to_event, best[:SIMILAR])), searched

    def _what_goes(self, user: str, asked: str) -> Preview:
        """`asked` is the id of a fact, or of a message of the user."""
        facts = {"kind": "fact", "user": user}
        fact = self._collection.find_one({**facts, "_id": asked})
        if fact is None:
            mine = {"_id": asked, "kind": "event", "user": user, "role": "user"}
            message = self._collection.find_one(mine)
            if message is None:
                raise ValueError(f"User {user!r} has no fact or message {asked!r}.")
            # A correction goes as its fact does, or the wrong fact would come back.
            if message["conversation"] is None:
                fact = self._collection.find_one({**facts, "source": asked})
        chain = older = [fact] if fact else []
        while older := self._find({**facts, **closed_by(_ids(older))}):
            chain = [*chain, *older]
        sources = [fact["source"] for fact in chain] if fact else [asked]
        messages = self._find({"kind": "event", "user": user, "_id": {"$in": sources}})
        others = self._find({**facts, "source": {"$in": sources}, "_id": {"$nin": _ids(chain)}})
        gone = _ids([*chain, *others])
        stay = {**facts, "_id": {"$nin": gone}}
        said = [fact["statement"]] if fact else [other["statement"] for other in others]
        left = self._left_behind(user, _facts([*chain, *others]))
        return Preview(
            id=asked,
            fact=to_fact(fact) if fact else None,
            replaced=_facts(chain[1:]),
            messages=tuple(map(to_event, messages)),
            others=_facts(others),
            replies=self._may_repeat(user, {*_ids(messages)}, {*gone}),
            current_again=_facts(old for old, heir in left if not heir),
            same_text=_facts(self._find({**stay, "current": True, "statement": {"$in": said}})),
            waiting=(),
        )

    def _may_repeat(self, user: str, messages: set[str], facts: set[str]) -> tuple[MayRepeat, ...]:
        """Every reply that had one of these in its request, or a reply that had.

        A conversation knows it from the moment that a message said it there, or it was sent. A
        reply holds itself what it was sent, so it is found also if its question is gone.
        """
        # All events at once, because one query for each conversation is too slow for thousands.
        found = self._find({"kind": "event", "user": user})
        events = {event["_id"]: event for event in found}
        # The messages that are one of these, or whose request held one, replies included.
        gone = facts | messages
        told = {id for id, event in events.items() if id in messages or _was_sent(event, gone)}
        # Those that are told, and the replies to a message that is.
        holds = {
            id
            for id, event in events.items()
            if id in told or not told.isdisjoint(event.get("answers", ()))
        }
        # Since when each conversation has held one, by MongoDB's clock. A correction has no
        # `began`, and no conversation that a reply is in.
        since: dict[str | None, datetime] = {}
        for event in (events[id] for id in holds):
            if "began" in event:
                here = event["conversation"]
                since[here] = min(since.setdefault(here, event["began"]), event["began"])
        holding: set[str] = set()  # The conversations that have held one so far.
        replies = []
        for id, event in events.items():
            if id in holds:
                holding.add(event["conversation"])
            if event["role"] != "assistant":
                continue
            # By `began`, because the clocks of two servers differ, and by the order in which they
            # were said, for turns that ran at the same time. Either is enough.
            first = since.get(event["conversation"])
            later = first is not None and event.get("began", first) >= first
            if later or event["conversation"] in holding:
                replies.append(event)

        def why(reply: Document) -> Literal["answers", "sent", "later"]:
            if not messages.isdisjoint(reply["answers"]):
                return "answers"
            return "sent" if not told.isdisjoint([reply["_id"], *reply["answers"]]) else "later"

        listed = [
            MayRepeat(
                reply=to_event(reply),
                asked=tuple(to_event(events[id]) for id in reply["answers"] if id in events),
                why=why(reply),
            )
            for reply in replies
        ]
        order = ("answers", "sent", "later")
        return tuple(sorted(listed, key=lambda one: (order.index(one.why), one.reply.time)))

    def forget(self, user: str, preview: Preview, keep: Ids[str] | Literal["all"]) -> Forgotten:
        shown = {one.reply.id for one in preview.replies}
        if keep != "all" and (isinstance(keep, str) or not shown.issuperset(keep)):
            raise ValueError('`keep` must be "all", or ids of replies that the preview shows.')
        with patience():
            self._keys.hold(user)  # If a dead process does, this fails as soon as a turn would.
        try:
            with longest_forget():
                forgotten = self._keys.transaction(lambda: self._forget(user, preview, keep))
        except _MoreGoesError:
            raise PreviewChangedError(self.preview(user, preview.id)) from None
        try:
            self._clear(user)
        except (PyMongoError, TimeoutError):
            # It is forgotten, and the caller has to know. No one reads the old threads any more.
            logger.warning("Old threads are still stored. The user's next turn deletes them.")
        return forgotten

    def _forget(self, user: str, shown: Preview, keep: Ids[str] | Literal["all"]) -> Forgotten:
        # First, unlike in a turn. Otherwise what the user says meanwhile gets in between, and a
        # forget that takes longer than they need for a message would begin again each time.
        self._keys.hold(user)
        now = self._what_goes(user, shown.id)
        facts = {fact.id for fact in _going(now)}
        # No more messages either: one goes only for a fact that came from it, or if asked for.
        if not facts <= {fact.id for fact in _going(shown)}:
            raise _MoreGoesError
        messages = {message.id for message in now.messages}
        kept = {one.reply.id for one in now.replies if keep == "all" or one.reply.id in keep}
        replies = {one.reply.id for one in now.replies} - kept
        mine = {"user": user}
        for old, heir in self._left_behind(user, _going(now)):
            last = f"changes.{len(old['changes']) - 1}.replaced_by"
            again = {"$set": {"current": True}, "$pop": {"changes": 1}}
            self._collection.update_one(
                {**mine, "_id": old["_id"]}, {"$set": {last: heir}} if heir else again
            )
        self._collection.delete_many({**mine, "kind": "fact", "_id": {"$in": [*facts]}})
        self._pass_on_what_was_sent(user, [*messages])
        # Only a marker stays, so that nobody can store the message again by sending it again.
        marker = {"_id": "$_id", "kind": "forgotten", "user": "$user"}
        self._collection.update_many(
            {**mine, "kind": "event", "_id": {"$in": [*messages, *replies]}},
            [{"$replaceWith": marker}],
        )
        asked = {m.id for one in now.replies if one.reply.id in replies for m in one.asked}
        self._unset_statements(user, [*asked - messages])
        self._keys.change(user)
        return Forgotten(tuple(facts), tuple(messages), tuple(replies), tuple(kept))

    def _pass_on_what_was_sent(self, user: str, questions: list[str]) -> None:
        """Give the replies of these messages what they were sent, before the messages go.

        A reply that 2.0 stored does not say it itself, and a kept one may repeat it.
        """
        asked = {"kind": "event", "user": user, "_id": {"$in": questions}}
        for question in self._find({**asked, "ever_sent": {"$ne": []}}):
            replies = {"kind": "event", "user": user, "role": "assistant"}
            sent = {"$each": question.get("ever_sent", [])}
            self._collection.update_many(
                {**replies, "answers": question["_id"]}, {"$addToSet": {"ever_sent": sent}}
            )

    def _unset_statements(self, user: str, questions: list[str]) -> None:
        """Take these messages, whose reply went, out of search if no reply of theirs is left."""
        mine = {"kind": "event", "user": user}
        asked = {**mine, "_id": {"$in": questions}}
        fields = {"conversation": 1, "answered_by": 1}
        stored = list(self._collection.find(asked, fields))
        lost = {*_ids(stored)} - answered(self._collection, user, stored)
        unset = {"$unset": {"statement": "", "embedding": ""}}
        self._collection.update_many({**mine, "_id": {"$in": [*lost]}}, unset)

    def _left_behind(self, user: str, going: Iterable[Fact]) -> list[tuple[Document, str | None]]:
        """The facts that stay and were replaced by one that goes, each with its heir if it has one.

        The heir is a fact that stays and has overtaken the one that goes.
        """
        gone = {fact.id: fact for fact in going}
        stay = {"kind": "fact", "user": user, "_id": {"$nin": [*gone]}}
        found = self._find({**stay, **closed_by([*gone])})
        return [(old, _heir(old["changes"][-1]["replaced_by"], gone)) for old in found]

    def forget_user(self, user: str) -> None:
        with patience():
            self._keys.change(user, leaving=True)
        # Again if a newer call has marked them once more, so that nothing is left at the end.
        while self._keys.is_leaving(user):
            self._clear(user)

    def _clear(self, user: str) -> None:
        """`ThreadKeys.clear`, and once more if it fails: PyMongo sends no `delete_many` again."""
        with suppress(PyMongoError, TimeoutError):
            return self._keys.clear(user)
        with timeout(LONGEST_FORGET):  # So that a MongoDB that is gone does not hold it twice.
            self._keys.clear(user)

    def _find(self, where: Document) -> list[Document]:
        """The documents, the one that was said first first."""
        return list(self._collection.find(where, {"embedding": 0}).sort("time", ASCENDING))


def _heir(id: str, gone: dict[str, Fact]) -> str | None:
    """Who has the place of the fact `id` once `gone` are deleted. None if nobody has taken it."""
    while fact := gone.get(id):
        if fact.current:
            return None
        id = fact.changes[-1].replaced_by or ""  # A fact that is not current was replaced last.
    return id


def _was_sent(event: Document, gone: set[str]) -> bool:
    """Whether one of these facts or messages was sent with the message, in any try of it.

    Of a reply: with one of the messages that it answered.
    """
    return not gone.isdisjoint(event.get("ever_sent", ()))


def _going(preview: Preview) -> list[Fact]:
    """The facts that go."""
    named = [preview.fact] if preview.fact else []
    return [*named, *preview.replaced, *preview.others]


def _ids(documents: Iterable[Document]) -> list[str]:
    return [document["_id"] for document in documents]


def _facts(documents: Iterable[Document]) -> tuple[Fact, ...]:
    return tuple(map(to_fact, documents))

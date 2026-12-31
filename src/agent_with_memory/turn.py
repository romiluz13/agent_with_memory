"""What one turn reads and stores. `Memory` makes a `Turn` for `UserMemoryMiddleware`."""

import logging
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from datetime import UTC, datetime, timedelta

from bson import ObjectId
from langchain_core.messages import AnyMessage
from pymongo import ASCENDING
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from agent_with_memory.documents import (
    Document,
    Event,
    Fact,
    NewFact,
    to_event,
    to_fact,
)
from agent_with_memory.queries import (
    answered,
    closed_by,
    closing,
    current,
    facts_by_id,
    newest,
    own_event,
    recallable,
)
from agent_with_memory.search import CANDIDATES, OVER_FETCH, Query, Search, statement_of
from agent_with_memory.thread_keys import FORGOTTEN, ForgottenError, Run, ThreadKeys
from agent_with_memory.time_limits import patience

# Recall gives all current facts up to this many. Of more it gives this many: up to `FOUND` that
# search finds, and the newest for the rest.
FACTS = 20
FOUND = 10

# How many past messages are sent, at most.
MESSAGES = 5

# What makes two messages with the same id the same message.
SAID = ("_id", "kind", "user", "conversation", "role", "text")


logger = logging.getLogger(__name__)


class Turn:
    """One turn of one user in one conversation, from their messages to the facts in them.

    It holds the thread key that its run began with. If something was forgotten since then, whatever
    would store text raises a `ForgottenError` and stores nothing.
    """

    def __init__(
        self,
        collection: Collection[Document],
        search: Search,
        keys: ThreadKeys,
        run: Run,
        recall_messages: bool,
    ) -> None:
        self._collection = collection
        self._recall_messages = recall_messages
        self._search = search
        self._keys = keys
        self.run = run
        self._user, self._conversation, self._key = run.user, run.conversation, run.key
        # Only events have a conversation. With the kind, a count could not be read from the index.
        self._here = {"user": run.user, "conversation": run.conversation}

    # Before the model is called

    def remember(self, *messages: AnyMessage) -> None:
        """Store what the user said. Of a message that is already stored only `began` changes."""
        now = datetime.now(UTC)
        # A moment apart, so that a message can correct the one before it.
        # Marked as having no facts as they are stored, so that nothing said can be lost unseen.
        events = [
            self._new_event("user", message, now + timedelta(milliseconds=place))
            | {"extraction_failed": True, "extraction_tries": 0}
            for place, message in enumerate(messages)
        ]
        self._write(lambda: self._store_events(events, self.run.began))

    def questions_that_lost_a_reply(self, ids: Sequence[str]) -> tuple[set[str], set[str]]:
        """Of these messages of the user, those whose last reply was forgotten.

        And of those, the ones that have no other reply either. Asked of the events, because the
        thread may be gone, and a caller may still have all of it, also in another conversation.
        """
        if not self.run.forgotten:
            return set(), set()
        mine = {"user": self._user, "_id": {"$in": ids}}
        mine["answered_by"] = {"$in": [*self.run.forgotten]}
        found = self._collection.find(mine, {"conversation": 1})
        lost = {event["_id"]: event["conversation"] for event in found}
        there = {"$in": [*lost.values()]}
        replies = {"user": self._user, "conversation": there, "role": "assistant"}
        kept = self._collection.find({**replies, "answers": {"$in": [*lost]}}, {"answers": 1})
        return set(lost), set(lost) - {id for reply in kept for id in reply["answers"]}

    def count_replies(self) -> int:
        """How many replies are stored in this conversation."""
        return self._collection.count_documents({**self._here, "role": "assistant"})

    def completed_turns(self, apart_from: frozenset[str]) -> tuple[list[Event], int]:
        """The turns that have a reply, in the order in which they began, and how many replies.

        Two turns at once may answer the same message. It stands before the first of the replies.
        `apart_from` holds the messages that are sent now. A turn goes without those of them that it
        had, and without those that were forgotten, and it is left out if it had no other. A message
        whose reply was forgotten is left out too, because it may say again what was forgotten, and
        because questions without answers confuse a model.

        The thread is right if it was made from every reply. So a reply counts although all its
        messages were forgotten: it will never be in a thread. It does not count if one of its
        messages is sent again without it, or if its turn began after this one, because the message
        or the turn is not in its place then. The next turn finds the count too low and puts that
        right.
        """
        in_order = [("began", ASCENDING), ("time", ASCENDING)]
        events = {event["_id"]: event for event in self._collection.find(self._here).sort(in_order)}
        replies = [event for event in events.values() if event["role"] == "assistant"]
        turns: dict[str, Event] = {}
        for reply in replies:
            asked = [id for id in reply["answers"] if id in events and id not in apart_from]
            for id in [*asked, reply["_id"]] if asked else []:
                turns.setdefault(id, to_event(events[id]))
        in_place = [
            reply
            for reply in replies
            if reply["began"] <= self.run.began
            and (reply["_id"] in apart_from or apart_from.isdisjoint(reply["answers"]))
        ]
        return list(turns.values()), len(in_place)

    def recall(
        self, asked: Sequence[str], history: AbstractSet[str] = frozenset()
    ) -> tuple[list[Fact], list[Document]]:
        """Choose what goes with the user's messages `asked`, and store the receipt on the last.

        Gives the facts and the past messages that were chosen. They are not read back from the
        receipt, because another try of the message may store its own meanwhile.

        Of the facts the newest come first, then what only search found for the messages. The newest
        are read from the collection, because the search indexes lag behind it. Past messages are
        chosen only with `recall_messages`, and none that the request holds already: `history` are
        the ids of the messages before this turn that it carries.
        """
        text = "\n".join(self._own_event(id)["text"] for id in asked)
        # One more than are sent, to know whether there is anything to search for.
        latest = newest(self._collection, current(self._user), "current_since", FACTS + 1)
        queries = []
        if len(latest) > FACTS:
            queries.append(Query(current(self._user), FOUND, FOUND * OVER_FETCH))
        elif not self._recall_messages:
            self._search.look()  # With it on, the search below looks, within its one time limit.
        if self._recall_messages:
            said = {"kind": "event", "user": self._user}
            queries.append(Query(said, CANDIDATES, CANDIDATES))
        results = self._search.find_each(text, *queries) if queries else []
        found, searched = results[0] if len(latest) > FACTS else ([], "unused")
        newest_places = {d["_id"]: place for place, d in enumerate(latest[:FACTS], 1)}
        found_places = {document["_id"]: place for place, document in enumerate(found, 1)}
        chosen = {document["_id"]: document for document in _choose(latest, found)}
        seen = [
            {"id": id, "newest": newest_places.get(id), "found": found_places.get(id)}
            for id in chosen
        ]
        receipt: Document = {"search": searched, "facts": seen}
        messages: list[Document] = []
        if self._recall_messages:
            candidates, message_search = results[-1]
            held = history | set(asked)
            ids = [c["_id"] for c in candidates if c["_id"] not in held]
            # One whose fact is sent already says least that is new, so it goes last.
            known = {fact["source"] for fact in chosen.values()}
            found_messages = recallable(self._collection, self._user, ids)
            messages = sorted(found_messages, key=lambda m: m["_id"] in known)[:MESSAGES]
            receipt["messages"] = [message["_id"] for message in messages]
            receipt["message_search"] = message_search
        # Raises if something was forgotten meanwhile, before any model is sent it.
        # The receipt is that of this try. A reply of an earlier one may repeat what that one sent.
        ever = [*chosen, *receipt.get("messages", ())]
        sent = {"$set": {"receipt": receipt}, "$addToSet": {"ever_sent": {"$each": ever}}}
        self._write(lambda: self._collection.update_one(self._message(asked[-1]), sent))
        return [to_fact(document) for document in chosen.values()], messages

    # At each call of the model or a tool

    def refuse_if_forgotten(self) -> None:
        """Raise a `ForgottenError` if something was forgotten since the run began.

        What the turn holds may repeat it. What is on its way already cannot be called back.
        """
        if not self._keys.is_current(self.run):
            raise ForgottenError(FORGOTTEN)

    def recalled(self, message_id: str) -> list[Fact]:
        """The facts that recall chose for this message, read back by its receipt.

        One that was replaced since is still among them. One that was deleted is not.
        """
        ids = [seen["id"] for seen in self._own_event(message_id)["receipt"]["facts"]]
        facts = facts_by_id(self._collection, self._user, ids)
        return [facts[id] for id in ids if id in facts]

    def past_messages(self, message_id: str) -> list[Document]:
        """The past messages that recall chose for this message, read back by its receipt.

        Each has the `statement` and the `time` of it. One that was deleted since is not among them.
        """
        if not self._recall_messages:
            return []
        ids = self._own_event(message_id)["receipt"].get("messages", [])
        mine = {"_id": {"$in": ids}, "kind": "event", "user": self._user}
        stored = self._collection.find({**mine, "statement": {"$exists": True}}, {"embedding": 0})
        messages = {message["_id"]: message for message in stored}
        return [messages[id] for id in ids if id in messages]

    def refuse_if_older(self, began: datetime) -> None:
        """Raise if the user has said something in this conversation after the turn began."""
        newer = {**self._here, "role": "user", "began": {"$gt": began}}
        if self._collection.find_one(newer):
            raise ValueError(
                "The user has said something since this turn began, so the tool that waited for "
                "approval did not run. If they still want it, send the message again."
            )

    def questions(self, ids: Sequence[str]) -> list[Event]:
        """These messages of the user, as they were stored."""
        return [to_event(self._own_event(id)) for id in ids]

    @patience()
    def note_added(self, message_id: str, added: Sequence[str]) -> None:
        """Record which messages in the turn of this one look like the user's and are not."""
        self._update(message_id, {"added": added})

    def added(self, message_id: str) -> list[str]:
        """The ids that `note_added` recorded."""
        event = self._collection.find_one(self._message(message_id))
        return list(event.get("added", [])) if event else []

    # After the reply

    def remember_reply(
        self, reply: AnyMessage, asked: Sequence[str], began: datetime
    ) -> list[Document]:
        """Store the reply to the user's messages `asked`. This completes the turn.

        The reply keeps what its questions were sent. With `recall_messages` each question gets its
        `statement` too, from which on search finds it. They are returned, for
        `add_message_vectors`.

        `began` is when the turn did, also if it was paused since and this is a later run.
        """
        event = self._new_event("assistant", reply, datetime.now(UTC))
        # Two turns at once may answer the same message, and `answered_by` keeps only the last.
        event["answers"] = [*asked]

        statements: list[Document] = []

        def store() -> None:
            mine = {"_id": {"$in": asked}, "kind": "event", "user": self._user}
            questions = list(self._collection.find(mine, {"text": 1, "ever_sent": 1}))
            # The reply was told what its questions were, and keeps that if they are forgotten.
            event["ever_sent"] = sorted({id for q in questions for id in q.get("ever_sent", ())})
            self._store_events([event], began)
            statements.clear()  # The transaction may run again.
            for question in questions:
                fields: Document = {"answered_by": reply.id}
                if self._recall_messages and (statement := statement_of(question["text"])):
                    fields["statement"] = statement
                    statements.append({"_id": question["_id"], "statement": statement})
                self._update(question["_id"], fields)

        self._write(store)
        return statements

    def add_message_vectors(self, statements: Sequence[Document]) -> None:
        """Give the stored statements of messages their vectors, if they are made here.

        After the reply is stored, because a slow embeddings object must not lose it.
        """
        embedded = [dict(statement) for statement in statements]
        try:
            self.refuse_if_forgotten()  # It may have waited, so not to the embeddings either.
            self._search.add_vectors(embedded)
            if vectors := [one for one in embedded if "embedding" in one]:

                def store() -> None:
                    for one in vectors:
                        # Only where it still stands, so that nothing forgotten gets a vector.
                        same = {**self._message(one["_id"]), "statement": one["statement"]}
                        update = {"$set": {"embedding": one["embedding"]}}
                        self._collection.update_one(same, update)

                self._write(store)
        except Exception as error:
            # The turn is complete without them. Only the type: the rest may hold the user's words.
            why = type(error).__name__
            logger.warning("A message is stored without a vector, found by words only (%s)", why)

    def start_extraction(self, message_id: str) -> tuple[str, str | None, list[Fact]]:
        """What an extractor needs for this message of the user.

        Gives its text, the reply before it, and the facts that are current apart from what the
        message itself has changed.
        """
        event = self._own_event(message_id)
        replies = {**self._here, "role": "assistant", "time": {"$lt": event["time"]}}
        previous = newest(self._collection, replies, "time", 1)
        own = [fact["_id"] for fact in self._facts_from(message_id)]
        others = {"kind": "fact", "user": self._user, "_id": {"$nin": own}}
        as_before = {**others, "$or": [{"current": True}, closed_by(own)]}
        facts = newest(self._collection, as_before, "current_since")
        return event["text"], previous[0]["text"] if previous else None, [to_fact(f) for f in facts]

    def has_failed(self, message_id: str) -> bool:
        """Whether the message of the user still says `extraction_failed`."""
        return bool(self._own_event(message_id).get("extraction_failed"))

    def may_retry(self, message_id: str) -> bool:
        """Whether a retry may take this failed message of the user.

        Not one without a stored reply, because its turn failed or still runs. And not one of a turn
        that began before the user's last forget: it may say again what was forgotten.
        """
        event = self._own_event(message_id)
        since_forget = self.run.forgot is None or event["began"] > self.run.forgot
        return (
            bool(event.get("extraction_failed"))
            and since_forget
            and bool(answered(self._collection, self._user, [event]))
        )

    def count_try(self, message_id: str, most: int) -> bool:
        """Count one automatic retry of the message. False if it is not to be retried.

        Because it has had `most` already, or no longer says that it failed, or something was
        forgotten since this turn began: the message may be a new one of a user who is back.
        """
        below = {**self._message(message_id), "extraction_tries": {"$lt": most}}
        below["extraction_failed"] = True
        counted = 0

        def count() -> None:
            nonlocal counted
            counted = self._collection.update_one(
                below, {"$inc": {"extraction_tries": 1}}
            ).modified_count

        with suppress(ForgottenError):
            self._write(count)
            return counted == 1
        return False

    def set_facts(
        self, message_id: str, facts: Sequence[NewFact], *, only_failed: bool = False
    ) -> None:
        """Store the facts found in this message of the user, and no others from that message.

        A fact that an earlier attempt found too stays as it is. Its other facts are deleted, and
        what they replaced is current again. But once a later message or the user has changed one of
        the message's facts, nothing here changes: that was decided with more knowledge. With
        `only_failed`, nothing changes either once another extraction has stored its facts.

        `replaces` is only a proposal. Of the facts it names, those that are this user's, current,
        said earlier and not restored since are replaced. The others stay as they are.
        """
        embedded: list[Document] = [{"statement": fact.text} for fact in facts]
        # The extractor may have taken long, and what was forgotten goes to no embeddings either.
        self.refuse_if_forgotten()
        # Before the transaction, because it can take long.
        self._search.add_vectors(embedded)

        def store() -> None:
            event = self._own_event(message_id)
            if only_failed and not event.get("extraction_failed"):
                return
            earlier = self._facts_from(message_id)
            if not any(fact["changes"] for fact in earlier):
                self._store_facts(event, earlier, facts, embedded)
            self._update(message_id, {"extraction_failed": False})

        self._write(store)

    def _store_facts(
        self,
        event: Document,
        earlier: Sequence[Document],
        facts: Sequence[NewFact],
        embedded: Sequence[Document],
    ) -> None:
        stored = {fact["_id"] for fact in earlier}
        known = {fact["statement"]: fact["_id"] for fact in earlier}
        now = datetime.now(UTC)
        documents = [
            {
                **statement_and_vector,
                "_id": known.pop(fact.text, None) or str(ObjectId()),
                "kind": "fact",
                "user": self._user,
                "source": event["_id"],
                "time": event["time"],
                "current": True,
                "current_since": now,
                "changes": [],
            }
            for fact, statement_and_vector in zip(facts, embedded, strict=True)
        ]
        if new := [document for document in documents if document["_id"] not in stored]:
            self._collection.insert_many(new)
        replaces = {d["_id"]: f.replaces for d, f in zip(documents, facts, strict=True)}
        mine = {"kind": "fact", "user": self._user}
        for fact_id in stored:
            # Current again is what it replaced and no longer does.
            again = {"_id": {"$nin": replaces.get(fact_id, ())}, **mine, **closed_by([fact_id])}
            self._collection.update_many(again, {"$set": {"current": True}, "$pop": {"changes": 1}})
        if gone := stored - replaces.keys():
            self._collection.delete_many({"_id": {"$in": [*gone]}, **mine})
        for fact_id, replaced in replaces.items():
            if replaced:
                may_be_replaced = {
                    "_id": {"$in": replaced},
                    **current(self._user),
                    "time": {"$lt": event["time"]},
                    # The last change of a current fact is that the user restored it.
                    "changes.time": {"$not": {"$gte": event["time"]}},
                }
                self._collection.update_many(may_be_replaced, closing(fact_id, now))

    # What several of these need

    def _write(self, changes: Callable[[], object]) -> None:
        self._keys.write(self._user, self._key, changes)

    def _new_event(self, role: str, message: AnyMessage, time: datetime) -> Document:
        return {
            "_id": message.id,
            "kind": "event",
            "user": self._user,
            "conversation": self._conversation,
            "role": role,
            "text": message.text,
            "time": time,
        }

    def _store_events(self, events: Sequence[Document], began: datetime) -> None:
        for event in events:
            # The id comes from the caller, so finding it is not enough: all of this must match.
            said = {field: event[field] for field in SAID}
            with suppress(DuplicateKeyError):
                # The last try counts, also if one that began earlier stores the message later.
                stored = {"$setOnInsert": event, "$max": {"began": began}}
                self._collection.update_one(said, stored, upsert=True)
                continue
            raise ValueError(
                f"The message id {event['_id']!r} is already taken by something else. "
                "Send the message with a new id, or without one."
            )

    def _message(self, message_id: str) -> Document:
        """Matches one message of the user."""
        return {"_id": message_id, "kind": "event", "user": self._user}

    def _update(self, message_id: str, fields: Document) -> None:
        self._collection.update_one(self._message(message_id), {"$set": fields})

    def _own_event(self, message_id: str) -> Document:
        return own_event(self._collection, self._user, message_id)

    def _facts_from(self, message_id: str) -> list[Document]:
        """The facts that came from one message, current or not."""
        mine = {"kind": "fact", "user": self._user, "source": message_id}
        return list(self._collection.find(mine))


def _choose(latest: Sequence[Document], found: Sequence[Document]) -> list[Document]:
    """All that was found and the newest to make `FACTS`, those among the newest first."""
    found_ids = {document["_id"] for document in found}
    fill = [d["_id"] for d in latest if d["_id"] not in found_ids][: FACTS - len(found)]
    first = [d for d in latest if d["_id"] in found_ids or d["_id"] in fill]
    return [*first, *found]

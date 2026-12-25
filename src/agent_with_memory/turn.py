"""What one turn reads and stores. `Memory` makes a `Turn`, and only `MemoryMiddleware` uses it."""

from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta

from bson import ObjectId
from langchain_core.messages import AnyMessage
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from agent_with_memory.documents import Document, Event, Fact, NewFact, to_fact
from agent_with_memory.queries import closed_by, current, events_of, newest, own_event
from agent_with_memory.search import Search
from agent_with_memory.thread_keys import Run, ThreadKeys
from agent_with_memory.time_limits import patience

# Recall gives this many of the newest facts, and as many again that search finds.
FACTS = 10

# What makes two messages with the same id the same message.
SAID = ("_id", "kind", "user", "conversation", "role", "text")


class Turn:
    """One turn of one user in one conversation, from their messages to the facts in them.

    It holds the thread key that its run began with. If something was forgotten since then, whatever
    would store text raises a `ForgottenError` and stores nothing.
    """

    def __init__(
        self, collection: Collection[Document], search: Search, keys: ThreadKeys, run: Run
    ) -> None:
        self._collection = collection
        self._search = search
        self._keys = keys
        self._user, self._conversation, self._key = run.user, run.conversation, run.key
        self.forgotten = run.forgotten

    # Before the model is called

    def remember(self, *messages: AnyMessage) -> None:
        """Store what the user said. A message that is already stored stays as it is."""
        now = datetime.now(UTC)
        # A moment apart, so that a message can correct the one before it.
        events = [
            self._new_event("user", message, now + timedelta(milliseconds=place))
            for place, message in enumerate(messages)
        ]
        self._write(lambda: self._store_events(events))

    def completed_turns(self, apart_from: Sequence[str] = ()) -> list[Event]:
        """The user's messages that have a reply, each turn followed by it, in order of the replies.

        A turn with a message from `apart_from` goes without that message, or altogether if it had
        no other. A message whose reply was forgotten is left out too, because it may say again what
        was forgotten, and because questions without answers confuse a model.
        """
        events = events_of(self._collection, self._user, self._conversation)
        asked: dict[str, list[Event]] = {}
        for event in events:
            if event.answered_by and event.id not in apart_from:
                asked.setdefault(event.answered_by, []).append(event)
        return [
            event for reply in events if reply.id in asked for event in (*asked[reply.id], reply)
        ]

    def recall(self, asked: Sequence[str]) -> list[Fact]:
        """Choose the facts for the user's messages `asked`, and store the receipt on the last.

        The newest come first, then what search finds for the messages. The newest are read from the
        collection, because the search indexes lag behind it.
        """
        text = "\n".join(self._own_event(id)["text"] for id in asked)
        latest = newest(self._collection, current(self._user), "current_since", FACTS)
        found, searched = self._search.find(text, current(self._user), FACTS)
        newest_places = {document["_id"]: place for place, document in enumerate(latest, 1)}
        found_places = {document["_id"]: place for place, document in enumerate(found, 1)}
        chosen = {document["_id"]: document for document in [*latest, *found]}
        seen = [
            {"id": id, "newest": newest_places.get(id), "found": found_places.get(id)}
            for id in chosen
        ]
        receipt = {"search": searched, "facts": seen}
        # Raises if one of the facts was forgotten meanwhile, before any model is sent it.
        self._write(lambda: self._update(asked[-1], {"receipt": receipt}))
        return [to_fact(document) for document in chosen.values()]

    # At each call of the model

    def recalled(self, message_id: str) -> list[Fact]:
        """The facts that recall chose for this message, read back by its receipt.

        One that was replaced since is still among them. One that was deleted is not.
        """
        ids = [seen["id"] for seen in self._own_event(message_id)["receipt"]["facts"]]
        stored = {"_id": {"$in": ids}, "kind": "fact", "user": self._user}
        found = self._collection.find(stored, {"embedding": 0})
        facts = {document["_id"]: to_fact(document) for document in found}
        return [facts[id] for id in ids if id in facts]

    @patience()
    def note_added(self, message_id: str, added: Sequence[str]) -> None:
        """Record which messages in the turn of this one look like the user's and are not."""
        self._update(message_id, {"added": added})

    def added(self, message_id: str) -> list[str]:
        """The ids that `note_added` recorded."""
        event = self._collection.find_one(self._message(message_id))
        return list(event.get("added", [])) if event else []

    # After the reply

    def remember_reply(self, reply: AnyMessage, asked: Sequence[str]) -> None:
        """Store the reply to the user's messages `asked`. This completes the turn."""
        event = self._new_event("assistant", reply, datetime.now(UTC))
        # Two turns at once may answer the same message, and `answered_by` keeps only the last.
        event["answers"] = [*asked]

        def store() -> None:
            self._store_events([event])
            for message_id in asked:
                self._update(message_id, {"answered_by": reply.id})

        self._write(store)

    def start_extraction(self, message_id: str) -> tuple[str, str | None, list[Fact]]:
        """What an extractor needs for this message of the user.

        Gives its text, the reply before it, and the facts that are current apart from what the
        message itself has changed. The message counts as failed until `set_facts` is done, so that
        a crash in between shows too.
        """
        event = self._own_event(message_id)
        self._mark_extraction(message_id, failed=True)
        replies = {
            "kind": "event",
            "user": self._user,
            "conversation": event["conversation"],
            "role": "assistant",
            "time": {"$lt": event["time"]},
        }
        previous = newest(self._collection, replies, "time", 1)
        own = [fact["_id"] for fact in self._facts_from(message_id)]
        others = {"kind": "fact", "user": self._user, "_id": {"$nin": own}}
        as_before = {**others, "$or": [{"current": True}, closed_by(own)]}
        facts = newest(self._collection, as_before, "current_since")
        return event["text"], previous[0]["text"] if previous else None, [to_fact(f) for f in facts]

    def set_facts(self, message_id: str, facts: Sequence[NewFact]) -> None:
        """Store the facts found in this message of the user, and no others from that message.

        A fact that an earlier attempt found too stays as it is. Its other facts are deleted, and
        what they replaced is current again. But once a later message or the user has changed one of
        the message's facts, nothing here changes: that was decided with more knowledge.

        `replaces` is only a proposal. Of the facts it names, those that are this user's, current,
        said earlier and not restored since are replaced. The others stay as they are.
        """
        embedded: list[Document] = [{"statement": fact.text} for fact in facts]
        # Before the transaction, because it can take long.
        self._search.add_vectors(embedded)

        def store() -> None:
            event = self._own_event(message_id)
            earlier = self._facts_from(message_id)
            if not any(fact["changes"] for fact in earlier):
                self._store_facts(event, earlier, facts, embedded)
            self._mark_extraction(message_id, failed=False)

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
                change = {"time": now, "replaced_by": fact_id}
                self._collection.update_many(
                    may_be_replaced, {"$set": {"current": False}, "$push": {"changes": change}}
                )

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

    def _store_events(self, events: Sequence[Document]) -> None:
        for event in events:
            # The id comes from the caller, so finding it is not enough: all of this must match.
            said = {field: event[field] for field in SAID}
            with suppress(DuplicateKeyError):
                self._collection.update_one(said, {"$setOnInsert": event}, upsert=True)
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

    @patience()
    def _mark_extraction(self, message_id: str, *, failed: bool) -> None:
        self._update(message_id, {"extraction_failed": failed})

    def _own_event(self, message_id: str) -> Document:
        return own_event(self._collection, self._user, message_id)

    def _facts_from(self, message_id: str) -> list[Document]:
        """The facts that came from one message, current or not."""
        mine = {"kind": "fact", "user": self._user, "source": message_id}
        return list(self._collection.find(mine))

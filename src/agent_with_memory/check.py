"""`python -m agent_with_memory.check myapp.memory:memory`: do the promises hold on your setup?

It has a few turns of users of its own, on your database and through your `Memory`, with a scripted
model and extractor, and then removes those users. Each promise gets PASS, FAIL or UNKNOWN. What it
could not try, or could not see the end of, is UNKNOWN and never PASS.
"""

import copy
import importlib
import logging
import re
import secrets
import signal
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import bson
import pymongo
from bson import ObjectId, Regex
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langsmith import tracing_context
from pydantic import Field
from pymongo import ReadPreference
from pymongo.errors import ConnectionFailure, OperationFailure, PyMongoError

from agent_with_memory import search
from agent_with_memory.documents import Fact, NewFact
from agent_with_memory.memory import KEYS, Memory
from agent_with_memory.middleware import UserMemoryMiddleware
from agent_with_memory.queries import current
from agent_with_memory.thread_ids import own_id, owner, threads_of
from agent_with_memory.thread_keys import CHECKPOINTS, WRITES, ForgottenError
from agent_with_memory.vectors import MadeHere

USAGE = "Usage: python -m agent_with_memory.check module:name, where name is a Memory or makes one."
PROMISES: tuple[str, ...] = ("mongodb", "indexes", "unfinished-deletes", "threads", "recall")
PROMISES += ("second-user", "replaced", "search", "forgotten")
# The names of the check's own users: the prefix, and the whole of what follows it. A user of the
# app may begin its name the same way.
PREFIX = "agent-with-memory-check-"
OWN = PREFIX + "[0-9a-f]{12}-[ab]"
CONNECT = 5  # Seconds to reach MongoDB.
LIMIT = 20  # Seconds for one promise.
SEARCH_WAIT = 10  # Seconds for the search indexes to find a fact, shared between them.
NEW_USERS_FOR = 20  # Seconds in which the deletes of one more user are begun.
# A check's user this old was left by one that was killed.
LEFT_BEHIND = timedelta(minutes=10)
# The signals that asked the command to stop. It ends the turn that runs, and removes its users.
# An exception from a signal can arrive inside LangGraph's threads, and then Python never exits.
SIGNALS: list[int] = []

QUESTION = "What is my boat called?"
NOT_TRIED = (
    "Not tried: your agent with its tools, model and extractor, because the model and extractor of "
    "these turns were scripted; turns at once, approvals, and recall among more than 20 facts."
)
CANNOT_SEE = (
    "Cannot be seen from here: the oplog, backups, the search indexes' own files, traces, the "
    "model and embedding providers, other collections, files that other middleware or tools "
    "write, and the one unmarked checkpoint of a run that was killed."
)


class _Failed(Exception):
    """The promise does not hold."""


class _Unknown(Exception):
    """Nothing tells whether the promise holds."""


class _Model(BaseChatModel):
    """Keeps what it was sent, and repeats the last message, so a reply holds the facts sent."""

    requests: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "agent-with-memory-check"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.requests.append([message.text for message in messages])
        reply = AIMessage(f"Noted: {messages[-1].text}")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _extractor(
    message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
) -> list[NewFact]:
    replaces = tuple(fact.id for fact in current_facts)
    return [NewFact(message, replaces)] if message.startswith("My boat") else []


class _Check:
    def __init__(self, memory: Memory) -> None:
        self.memory = memory
        self.collection = memory._collection
        self.database = self.collection.database.with_options(
            read_preference=ReadPreference.PRIMARY
        )
        own = PREFIX + secrets.token_hex(6)
        self.alice, self.bob = f"{own}-a", f"{own}-b"
        # Words that are nowhere else, so that finding one means finding what these turns said.
        self.old, self.new = ("zq" + secrets.token_hex(6) for _ in range(2))
        self.passed: set[str] = set()
        self.verdicts: set[str] = set()
        self.model = _Model()
        self.middleware = UserMemoryMiddleware(memory, _extractor)

    def step(self, name: str, run: Callable[[], str], limit: float = LIMIT) -> None:
        """Print the verdict on one promise. `run` returns what to say if it holds."""
        try:
            with pymongo.timeout(limit):
                verdict, detail = "PASS", run()
        except _Unknown as found:
            verdict, detail = "UNKNOWN", str(found)
        except _Failed as found:
            verdict, detail = "FAIL", str(found)
        except Exception as error:
            lost = _lost(error)
            verdict = "UNKNOWN" if lost else "FAIL"
            detail = "no answer in time: run the check again" if lost else _named(error)
        if verdict == "PASS":
            self.passed.add(name)
        self.verdicts.add(verdict)
        print(f"{verdict:7} {name}: {detail}", flush=True)

    def needs(self, promise: str) -> None:
        if promise not in self.passed:
            raise _Unknown(f"not tried, because {promise!r} did not pass")

    def say(self, user: str, conversation: str, text: str) -> list[str]:
        """Have one turn, and give the texts that the model was sent, the current message last."""
        if SIGNALS:
            raise _Unknown("interrupted")
        agent = create_agent(self.model, middleware=[self.middleware], checkpointer=self.saver)
        config = self.memory.config(user, conversation)
        agent.invoke({"messages": [HumanMessage(text)]}, config)
        if failed := self.memory.failed_extractions(user):
            self.middleware.extract(user, failed[0].id)  # Raises what kept the fact from storing.
            raise _Unknown("saving a fact failed once, and worked when it was tried again")
        return self.model.requests[-1]

    # The promises, in the order in which they are tried

    def mongodb(self) -> str:
        try:
            self.database.command("ping")
        except PyMongoError as error:  # Also a time out: without MongoDB no promise holds.
            raise _Failed(f"it cannot be used ({_named(error)})") from None
        return "MongoDB answers"

    def indexes(self) -> str:
        usable = [
            list(index["key"])
            for index in self.collection.index_information().values()
            if not index.get("hidden") and "partialFilterExpression" not in index
        ]
        if missing := [keys for keys in KEYS if keys not in usable]:
            fields = "; ".join(", ".join(field for field, _ in keys) for keys in missing)
            raise _Failed(f"no index on {fields}. memory.create_indexes() makes them")
        self.search_indexes()
        return "all are there, and the search indexes answer queries"

    def search_indexes(self) -> None:
        found = {index["name"]: index for index in self.collection.list_search_indexes()}
        building = []
        for kind in sorted(self.memory._search._kinds):
            name = search.INDEXES[kind]
            index = found.get(name, {"status": "DOES_NOT_EXIST"})
            if index["status"] == "DOES_NOT_EXIST":
                raise _Failed(f"there is no search index {name}: memory.create_indexes() makes it")
            if index["status"] in ("DELETING", "FAILED", "STALE"):
                raise _Failed(
                    f"search index {name} is {index['status']}: delete it, then call "
                    "memory.create_indexes()"
                )
            if not index["queryable"]:
                building.append(f"{name} is {index['status']}")
        if building:
            raise _Unknown(f"not ready yet: {', '.join(building)}")

    def unfinished_deletes(self) -> str:
        """Remove what a killed check left, and finish forgets whose process died."""
        own = {"_id": {"$gte": {"user": PREFIX}, "$lt": {"user": PREFIX + "~"}}}
        for document in list(self.collection.find(own, {"key": 1})):
            user, made = document["_id"]["user"], ObjectId(document["key"]).generation_time
            if re.fullmatch(OWN, user) and made < datetime.now(UTC) - LEFT_BEHIND:
                self.memory.forget_user(user)
        # Only the documents of users have an object as their id, so no event is read. A user
        # whose `forget_user` was cut short has `threads_left` too, beside `leaving`.
        unfinished = {"_id": {"$gte": {}}, "threads_left": True}
        deadline, done = time.monotonic() + NEW_USERS_FOR, 0
        for document in list(self.collection.find(unfinished, {"_id": 1})):
            if time.monotonic() >= deadline:
                break
            self.memory._keys.clear(document["_id"]["user"])
            done += 1
        if left := self.collection.count_documents(unfinished):
            raise _Unknown(f"finished {done}, {left} left: run the check again")
        return (
            f"finished the delete of {_count(done, 'user')}"
            if done
            else "none were left unfinished"
        )

    def threads(self) -> str:
        """No stored thread is out of reach of a forget."""
        stored = {
            thread["_id"]
            for name in (CHECKPOINTS, WRITES)
            for thread in self.database[name].aggregate([{"$group": {"_id": "$thread_id"}}])
        }
        own_thread = f'\\["{OWN}", '
        kinds = [_kind(thread) for thread in stored if not re.match(own_thread, str(thread))]
        if plain := kinds.count("plain"):
            raise _Failed(
                f"{_count(plain, 'thread')} without a thread key: an agent with memory.config uses "
                "another checkpointer than memory.saver(), or another agent names its threads as a "
                "list of two names"
            )
        # Not "$", which in MongoDB also matches before a last line break.
        event = {"kind": "event", "user": {"$not": Regex(f"^{OWN}\\z")}}
        if "keyed" not in kinds and not self.collection.find_one(event, {"_id": 1}):
            raise _Unknown(
                "nothing that your app stored is here. Is this its database? Have one turn of "
                "your own agent first"
            )
        others = kinds.count("other")
        note = f". Not ours, and out of `forget`'s reach: {_count(others, 'other thread')}"
        return f"{_count(kinds.count('keyed'), 'thread')} under a thread key" + (
            note if others else ""
        )

    def recall(self) -> str:
        self.saver = self.memory.saver()
        self.say(self.alice, "one", f"My boat is named {self.old}.")
        # In the current message, where facts go. Anywhere else it could be a shared thread.
        if self.old not in self.say(self.alice, "two", QUESTION)[-1]:
            raise _Failed("a fact from one conversation was not sent in the next")
        return "a fact from one conversation was sent in the next"

    def second_user(self) -> str:
        self.needs("recall")
        # The same conversation name as the first user's, which must still be another thread.
        sent = self.say(self.bob, "one", QUESTION)
        kept = [fact.text for fact in self.memory.current_facts(self.bob)]
        kept += [event.text for event in self.memory.events(self.bob, "one")]
        if any(self.old in text for text in (*sent, *kept)):
            raise _Failed("a second user was given the first one's words")
        return "a second user was sent and shown nothing of the first"

    def replaced(self) -> str:
        self.needs("recall")
        self.say(self.alice, "three", f"My boat is now named {self.new}.")
        sent = self.say(self.alice, "four", QUESTION)
        if any(self.old in text for text in sent):
            raise _Failed("a replaced fact was sent")
        if self.new not in sent[-1]:
            raise _Failed("the fact that replaced it was not sent")
        return "a replaced fact was not sent, and the new one was"

    def search(self) -> str:
        try:
            self.search_indexes()
        except (_Failed, _Unknown):
            raise _Unknown("not tried: see 'indexes'") from None
        facts = self.memory.current_facts(self.alice)
        if not facts:
            raise _Unknown("not tried: no fact of the check was stored")
        fact, engine = facts[0], self.memory._search
        no_vector = {"_id": fact.id, "embedding": {"$exists": False}}
        if isinstance(engine._vectors, MadeHere) and self.collection.find_one(
            no_vector, {"_id": 1}
        ):
            raise _Failed(
                "a fact was stored without a vector: your embeddings object failed. If that was "
                "once, run the check again"
            )
        kinds, unsure = sorted(engine._kinds), []
        for kind in kinds:
            try:
                self.search_alone(kind, fact, SEARCH_WAIT / len(kinds))
            except _Unknown as found:  # The other index may still fail.
                unsure.append(str(found))
        if unsure:
            raise _Unknown(". ".join(dict.fromkeys(unsure)))  # "interrupted" once.
        return "a search found the fact, by words" + (
            " and by meaning" if "vector" in kinds else ""
        )

    def search_alone(self, kind: str, fact: Fact, wait: float) -> None:
        """With one index, because a hit of the other would hide that this one finds nothing."""
        engine = copy.copy(self.memory._search)
        engine._kinds, engine._missing, engine.error = {kind}, set(), None
        if kind == "text":
            engine._vectors = None  # Or your embeddings object is asked for nothing.
        name, deadline, pause = search.INDEXES[kind], time.monotonic() + wait, 0.2
        while True:
            found, searched = engine.find(fact.text, current(self.alice), 10)
            if any(document["_id"] == fact.id for document in found):
                return
            if time.monotonic() >= deadline or SIGNALS:
                break
            # Longer each time, because your embeddings object is asked each time.
            time.sleep(pause)
            pause *= 2
        if SIGNALS:
            raise _Unknown("interrupted")
        if error := engine.error:
            verdict = _Unknown if _lost(error) else _Failed
            raise verdict(
                f"{name}: {_named(error)}. If it stays, delete that index and call "
                "memory.create_indexes()"
            )
        if searched == "unavailable":
            raise _Failed(
                "no vector for the question: your embeddings object failed. If that was once, run "
                "the check again"
            )
        raise _Unknown(
            f"{name} did not find the fact within {wait:g} seconds. Once is lag. If it stays, the "
            "index has another definition: delete it and call memory.create_indexes()"
        )

    def forgotten(self) -> str:
        facts = self.memory.current_facts(self.alice)
        if not facts:
            raise _Unknown("not tried: no fact of the check was stored")
        preview = self.memory.preview(self.alice, facts[0].id)
        # With a replaced fact behind it, the words of both have to go.
        going = " ".join(fact.text for fact in [facts[0], *preview.replaced])
        both = [self.old, self.new]
        words = both if "replaced" in self.passed else [word for word in both if word in going]
        name = self.collection.name
        expected = {f"{name}.text", f"{name}.statement", CHECKPOINTS, WRITES}

        def places() -> set[str]:
            return {p for word in words for p in places_holding(self.memory, self.alice, word)}

        before = places()
        if expected - before - {place.split(".")[0] for place in before}:
            raise _Unknown("the scan did not find the text before the forget, so it proves nothing")
        self.memory.forget(self.alice, preview, keep=())
        if left := places():
            mine = {"_id": {"user": self.alice}, "threads_left": True}
            if self.collection.find_one(mine, {"_id": 1}):
                self.memory._keys.clear(self.alice)  # Raises why `forget` could not.
                if not places():  # Such as after one dropped connection.
                    raise _Unknown("the old threads were deleted only at a second try")
            raise _Failed(f"forgotten text is still stored in {', '.join(sorted(left))}")
        return (
            f"a forgotten text is in no document of its user in {name}, {CHECKPOINTS} and "
            f"{WRITES}. Other collections were not looked at"
        )

    def cleanup(self) -> str:
        left, why = [], ""
        for user in (self.alice, self.bob):  # Each on its own, so that one does not keep the other.
            try:
                try:
                    self.memory.forget_user(user)
                except Exception as error:
                    if not _lost(error):
                        raise
                    self.memory.forget_user(user)
                if self.stored(user):
                    left.append(user)
            except Exception as error:
                left.append(user)
                why = f"{_named(error)}. "
        if left:
            raise _Failed(
                f"{why}May still be stored: users {', '.join(left)}. The next check that runs more "
                "than 10 minutes later removes them"
            )
        return "the check's own users are removed"

    def stored(self, user: str) -> bool:
        anything = {"$or": [{"user": user}, {"_id": {"user": user}}]}
        return bool(self.collection.find_one(anything, {"_id": 1})) or any(
            self.database[name].find_one(threads_of(user), {"_id": 1})
            for name in (CHECKPOINTS, WRITES)
        )


def places_holding(memory: Memory, user: str, text: str) -> set[str]:
    """Every "collection.field" of this user whose raw value holds the text.

    It reads the user's documents in Memory's collection and their threads in both checkpoint
    collections, whatever their thread key, and no other collection.
    """
    collection = memory._collection
    database = collection.database.with_options(read_preference=ReadPreference.PRIMARY)
    of_user = {
        collection.name: {"user": user},
        CHECKPOINTS: threads_of(user),
        WRITES: threads_of(user),
    }
    return {
        f"{name}.{field}"
        for name, where in of_user.items()
        for document in database[name].find(where)
        for field, value in document.items()
        # As BSON, because text stays plain UTF-8 there, also inside a checkpoint's bytes.
        if text.encode() in bson.encode({"value": value})
    }


def check(memory: Memory) -> int:
    """Print a verdict for each promise, on the database of this Memory.

    Returns 0 if all passed, 1 if one failed, and 3 if none failed but one is unknown.
    """
    if not isinstance(memory, Memory):
        raise TypeError(f"check() takes a Memory, not a {type(memory).__name__}.")
    # The check's own turns are no one's to look at, and would fill your traces.
    with tracing_context(enabled=False):
        run = _Check(memory)
        run.step("mongodb", run.mongodb, CONNECT)
        if "mongodb" not in run.passed:
            for name in PROMISES[1:]:
                print(f"UNKNOWN {name}: not tried")
        else:
            try:
                for name in PROMISES[1:]:
                    if SIGNALS:
                        break
                    # It has its own limit on how long it goes on, which is checked between users.
                    limit = 3 * LIMIT if name == "unfinished-deletes" else LIMIT
                    run.step(name, getattr(run, name.replace("-", "_")), limit)
            finally:
                run.step("cleanup", run.cleanup)
    print(NOT_TRIED, CANNOT_SEE, sep="\n")
    return 1 if "FAIL" in run.verdicts else 3 if "UNKNOWN" in run.verdicts else 0


def _count(number: int, what: str) -> str:
    return f"{number} {what}{'' if number == 1 else 's'}"


def _kind(thread_id: Any) -> str:
    """ "keyed" if a forget reaches it, "plain" if it lacks the key, "other" if it is not ours."""
    stored = str(thread_id)
    with suppress(ValueError):
        owner(stored)
        return "plain"
    with suppress(ValueError):
        name = own_id(stored)
        owner(name)
        if ObjectId.is_valid(stored[len(name) :]):
            return "keyed"
    return "other"


def _lost(error: Exception) -> bool:
    """A time limit or a lost connection, which says nothing about the promise."""
    if isinstance(error, (TimeoutError, ConnectionFailure)):
        return True
    return isinstance(error, PyMongoError) and error.timeout  # It can come as any of its errors.


def _named(error: Exception) -> str:
    """The type, and the text only of an error that the package raised.

    A driver's or provider's text can hold what a user said, and this output ends up in CI logs.
    """
    frames = traceback.extract_tb(error.__traceback__)
    ours = frames and Path(frames[-1].filename).parent == Path(__file__).parent
    name = type(error).__name__
    # MongoDB's own name of the error is a fixed word of the server, such as "Unauthorized".
    if isinstance(error, OperationFailure) and (code := (error.details or {}).get("codeName")):
        name = f"{name}, {code}"
    return f"{name}: {error}" if ours and type(error) in (ValueError, ForgottenError) else name


def main(arguments: Sequence[str]) -> int:
    if len(arguments) != 1 or arguments[0].count(":") != 1:
        print(USAGE, file=sys.stderr)
        return 2
    module, name = arguments[0].split(":")
    try:
        found = getattr(importlib.import_module(module), name)
        if not isinstance(found, Memory) and callable(found):
            found = found()
    except (Exception, SystemExit) as error:  # A module may end the program, also with 0.
        why = f'python -c "from {module} import {name}; {name}()"'
        print(
            f"Could not load {arguments[0]} ({type(error).__name__}): {why} shows why.",
            file=sys.stderr,
        )
        return 2
    if not isinstance(found, Memory):
        print(f"{arguments[0]} is not a Memory. {USAGE}", file=sys.stderr)
        return 2
    # The package logs errors with their text, which may hold what a user said.
    log = logging.getLogger("agent_with_memory")
    log.addHandler(logging.NullHandler())
    log.propagate = False
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, _stop)
    try:
        code = check(found)
    except SystemExit:  # From the app's own code, such as its embeddings object.
        print("Your code ended the program, so the check did not finish.", file=sys.stderr)
        return 2
    return 128 + SIGNALS[0] if SIGNALS else code


def _stop(signum: int, frame: object) -> None:
    SIGNALS.append(signum)
    signal.signal(signum, signal.SIG_DFL)  # A second one ends the process at once.


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

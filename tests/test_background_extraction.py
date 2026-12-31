"""Extraction on background threads, and the retries of failed ones."""

import gc
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from threading import Event

import pytest
from conftest import Chat, Document, Meanings, ScriptedModel, extract, scripted_extractor, turn_of
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from pymongo.database import Database
from raw_scan import places_holding

from agent_with_memory import Extractor, Fact, Memory, NewFact, UserMemoryMiddleware


class Held:
    """The scripted extractor, which waits for `go` before it answers."""

    def __init__(self, extractor: Extractor = scripted_extractor) -> None:
        self.extractor = extractor
        self.entered, self.go = Event(), Event()
        self.read: list[str] = []
        self.passing: str | None = None  # A message that it does not wait with.

    def __call__(
        self, message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> Sequence[NewFact]:
        self.read.append(message)
        if message != self.passing:
            self.entered.set()
            assert self.go.wait(30), "the test never let the extractor go on"
        return self.extractor(message, previous_reply=previous_reply, current_facts=current_facts)


def behind(
    memory: Memory, extractor: Extractor, threads: int = 1
) -> tuple[Chat, UserMemoryMiddleware]:
    """A chat whose facts are extracted on background threads."""
    chat = Chat(memory)
    chat.model = ScriptedModel(messages=iter(("ok",) * 20))
    middleware = UserMemoryMiddleware(memory, extractor, background_extractors=threads)
    chat.agent = create_agent(chat.model, [], middleware=[middleware], checkpointer=chat.saver)
    return chat, middleware


def texts(memory: Memory, user: str = "alice") -> list[str]:
    return [fact.text for fact in memory.current_facts(user)]


def failed(memory: Memory, user: str = "alice") -> list[str]:
    return [event.text for event in memory.failed_extractions(user)]


def test_the_reply_returns_before_a_slow_extractor_ends_and_wait_waits(memory: Memory) -> None:
    extractor = Held()
    chat, middleware = behind(memory, extractor)

    result = chat.say("I live in Paris.")

    assert result["messages"][-1].text == "ok"
    assert extractor.entered.wait(30)
    assert texts(memory) == [] and failed(memory) == ["I live in Paris."]
    assert middleware.wait(0.1) is False
    extractor.go.set()
    assert middleware.wait(30) is True
    assert texts(memory) == ["Lives in Paris"] and failed(memory) == []


def test_one_users_messages_are_read_one_after_another_in_their_order(memory: Memory) -> None:
    extractor = Held()
    chat, middleware = behind(memory, extractor, threads=4)
    chat.say("I live in Paris.")
    chat.say("I have a zebra.", conversation="other")

    assert extractor.entered.wait(30) and middleware.wait(0.5) is False
    assert extractor.read == ["I live in Paris."]
    extractor.go.set()
    assert middleware.wait(30)
    assert extractor.read == ["I live in Paris.", "I have a zebra."]


def test_fewer_than_no_threads_is_refused(memory: Memory) -> None:
    with pytest.raises(ValueError, match="background_extractors"):
        UserMemoryMiddleware(memory, scripted_extractor, background_extractors=-1)


def forget_message(memory: Memory, text: str) -> None:
    [event] = [event for event in memory.events("alice", "first") if event.text == text]
    memory.forget("alice", memory.preview("alice", event.id), ())


@pytest.mark.parametrize("who", ["the running job's message", "the waiting job's message"])
def test_a_forget_while_jobs_run_and_wait_stores_nothing_of_them(
    db: Database[Document], memory: Memory, who: str, caplog: pytest.LogCaptureFixture
) -> None:
    extractor = Held()
    chat, middleware = behind(memory, extractor)
    chat.say("I live in Paris.")
    chat.say("I have a zebra.")
    assert extractor.entered.wait(30)
    assert places_holding("zebra", db), "the scan finds what is there"

    running = who == "the running job's message"
    gone, kept = ("Paris", "I have a zebra.") if running else ("zebra", "I live in Paris.")
    forget_message(memory, "I live in Paris." if running else "I have a zebra.")
    extractor.go.set()

    assert middleware.wait(30)
    assert places_holding(gone, db) == set()
    # The forget changed the thread key, so no job of before it stores anything.
    assert texts(memory) == [] and failed(memory) == [kept]
    assert extractor.read == ["I live in Paris."], "a forgotten turn is not sent to the extractor"
    assert "ForgottenError" in caplog.text and "zebra" not in caplog.text


def test_forget_user_while_jobs_run_and_wait_leaves_nothing(
    db: Database[Document], memory: Memory
) -> None:
    extractor = Held()
    chat, middleware = behind(memory, extractor)
    chat.say("I live in Paris.")
    chat.say("I have a zebra.")
    assert extractor.entered.wait(30)
    assert places_holding("Paris", db), "the scan finds what is there"

    memory.forget_user("alice")
    extractor.go.set()

    assert middleware.wait(30)
    assert [name for name in db.list_collection_names() if db[name].count_documents({})] == []
    assert extractor.read == ["I live in Paris."]


def test_a_job_leaves_a_message_that_was_extracted_meanwhile_alone(memory: Memory) -> None:
    held = Held()
    chat, middleware = behind(memory, held)
    chat.say("I live in Paris.")
    assert held.entered.wait(30)
    [event] = memory.events("alice", "first")[:1]

    extract(chat, event.id, NewFact("Lives by the Seine"))
    held.go.set()

    assert middleware.wait(30)
    assert texts(memory) == ["Lives by the Seine"]


def test_the_vector_of_a_message_is_made_after_the_reply_on_the_background_thread(
    db: Database[Document],
) -> None:
    go = Event()

    class Slow(Meanings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            assert go.wait(30)
            return super().embed_documents(texts)

    memory = Memory(db["memory"], Slow(), recall_messages=True)
    chat, middleware = behind(memory, scripted_extractor)
    watchdog = threading.Timer(20, go.set)
    watchdog.start()

    chat.say("I ate paella.")

    assert not go.is_set(), "the reply did not wait for the embeddings"
    go.set()
    watchdog.cancel()
    assert middleware.wait(30)
    said = db["memory"].find_one({"kind": "event", "role": "user"})
    assert said and said["embedding"]


class Flaky:
    """The scripted extractor, which cannot read what a user says of themselves while `down`."""

    def __init__(self) -> None:
        self.down = True
        self.read: list[str] = []

    def __call__(
        self, message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> list[NewFact]:
        self.read.append(message)
        if self.down and message.startswith("I "):
            raise RuntimeError(f"cannot read: {message}")
        return scripted_extractor(
            message, previous_reply=previous_reply, current_facts=current_facts
        )


def done(
    chat: Chat, middleware: UserMemoryMiddleware, said: str, conversation: str = "first"
) -> None:
    """A turn, and all the work that it left behind."""
    chat.say(said, conversation=conversation)
    assert middleware.wait(30)


def test_the_next_turn_retries_the_failed_messages_oldest_first(memory: Memory) -> None:
    extractor = Flaky()
    chat, middleware = behind(memory, extractor)
    done(chat, middleware, "I live in Paris.", "home")
    done(chat, middleware, "I have a zebra.", "pets")
    assert failed(memory) == ["I live in Paris.", "I have a zebra."]

    extractor.down, extractor.read = False, []
    done(chat, middleware, "Hello")

    assert extractor.read == ["Hello", "I live in Paris.", "I have a zebra."]
    assert sorted(texts(memory)) == ["Has a zebra", "Lives in Paris"] and failed(memory) == []


def test_a_message_is_retried_three_times_by_itself_and_by_hand_without_limit(
    memory: Memory, caplog: pytest.LogCaptureFixture
) -> None:
    extractor = Flaky()
    chat, middleware = behind(memory, extractor)
    done(chat, middleware, "I live in Paris.")
    [event] = memory.failed_extractions("alice")
    for _ in range(5):
        done(chat, middleware, "Hello")
    assert extractor.read.count("I live in Paris.") == 1 + 3

    assert middleware.extract_failed("alice") == [event.id]
    assert middleware.extract_failed("alice") == [event.id]
    assert extractor.read.count("I live in Paris.") == 1 + 3 + 2
    assert "RuntimeError" in caplog.text and "Paris" not in caplog.text

    extractor.down = False
    assert middleware.extract_failed("alice") == []
    assert texts(memory) == ["Lives in Paris"]


def test_retries_of_older_turns_leave_a_newer_message_its_own(memory: Memory) -> None:
    extractor = Flaky()
    held = Held(extractor)
    chat, middleware = behind(memory, held)
    # The first is still read while the others are said, so their work waits behind it.
    homes = [f"I live in {city}." for city in ("Paris", "Rome", "Oslo")]
    for said in ("Hello", *homes, "I have a cat."):
        chat.say(said)
    held.go.set()
    assert middleware.wait(30)
    assert "I have a cat." in failed(memory), "the extractor was down"

    extractor.down = False
    done(chat, middleware, "Hello again")

    assert "Has a cat" in texts(memory)


def test_a_retry_from_before_a_forget_counts_nothing_for_the_user_who_is_back(
    memory: Memory,
) -> None:
    """The retry is stopped between its two steps, which no agent can show."""
    home = HumanMessage("I live in Paris.", id="home")
    chat = Chat(memory)
    chat.use(Flaky())
    chat.say(home)
    stale = turn_of(memory)
    assert stale.may_retry("home")
    memory.forget_user("alice")
    chat.use(Flaky())
    chat.say(home)

    assert stale.count_try("home", 3) is False

    [event] = memory.failed_extractions("alice")
    assert event.id == "home"
    stored = memory._collection.find_one({"_id": "home"})
    assert stored is not None and stored["extraction_tries"] == 0


def test_by_default_nothing_is_retried(memory: Memory, chat: Chat) -> None:
    extractor = Flaky()
    chat.use(extractor)

    chat.say("I live in Paris.")
    extractor.down = False
    chat.say("Hello")

    assert extractor.read == ["I live in Paris.", "Hello"]
    assert failed(memory) == ["I live in Paris."]


def test_retries_skip_a_message_without_a_reply_and_one_of_before_retries(
    db: Database[Document], memory: Memory
) -> None:
    extractor = Flaky()
    chat, middleware = behind(memory, extractor)
    done(chat, middleware, "I have a zebra.")
    db["memory"].update_many({}, {"$unset": {"extraction_tries": ""}})  # As 2.0 stored it.
    Chat(memory).fail("I live in Paris.", conversation="other")

    extractor.down, extractor.read = False, []
    done(chat, middleware, "Hello", "third")

    assert extractor.read == ["Hello"]
    assert middleware.extract_failed("alice") == []
    assert failed(memory) == ["I have a zebra.", "I live in Paris."]


def test_after_a_forget_no_retry_takes_what_was_said_before_it(memory: Memory) -> None:
    extractor = Flaky()
    chat, middleware = behind(memory, extractor)
    done(chat, middleware, "I have a zebra.")
    done(chat, middleware, "Forget this")
    forget_message(memory, "Forget this")

    extractor.down, extractor.read = False, []
    done(chat, middleware, "Hello")

    assert middleware.extract_failed("alice") == []
    assert extractor.read == ["Hello"] and texts(memory) == []
    [event] = memory.failed_extractions("alice")
    middleware.extract("alice", event.id)  # The deliberate way still reads it.
    assert texts(memory) == ["Has a zebra"]

    extractor.down = True
    done(chat, middleware, "I live in Paris.")
    extractor.down = False
    assert middleware.extract_failed("alice") == [], "one said since the forget is taken"
    assert sorted(texts(memory)) == ["Has a zebra", "Lives in Paris"]


@pytest.mark.parametrize("by_hand", [True, False])
def test_a_forget_while_a_retry_runs_stores_nothing(
    db: Database[Document], memory: Memory, by_hand: bool
) -> None:
    extractor = Flaky()
    held = Held(extractor)
    held.go.set()
    chat, middleware = behind(memory, held)
    done(chat, middleware, "I live in Paris.")
    extractor.down = False
    held.go, held.entered = Event(), Event()

    if by_hand:
        returned: list[list[str]] = []
        retry = threading.Thread(
            target=lambda: returned.append(middleware.extract_failed("alice")), daemon=True
        )
        retry.start()
    else:
        held.passing = "Hello"
        chat.say("Hello")
    assert held.entered.wait(30)

    forget_message(memory, "I live in Paris.")
    held.go.set()

    if by_hand:
        retry.join(30)
        assert returned == [[]]
    assert middleware.wait(30)
    assert texts(memory) == [] and places_holding("Paris", db) == set()


def test_a_retry_of_a_user_who_was_forgotten_meanwhile_stores_nothing(
    db: Database[Document], memory: Memory
) -> None:
    extractor = Flaky()
    held = Held(extractor)
    held.go.set()
    chat, middleware = behind(memory, held)
    done(chat, middleware, "I live in Paris.")
    done(chat, middleware, "I have a zebra.")
    extractor.down = False
    held.go, held.entered = Event(), Event()
    retry = threading.Thread(target=lambda: middleware.extract_failed("alice"), daemon=True)
    retry.start()
    assert held.entered.wait(30), "the first of the two is read"

    memory.forget_user("alice")
    held.go.set()
    retry.join(30)

    assert not retry.is_alive()
    assert [name for name in db.list_collection_names() if db[name].count_documents({})] == []


def test_extracting_or_correcting_for_a_forgotten_user_stores_nothing(
    db: Database[Document], memory: Memory
) -> None:
    class ForgetsMeanwhile(Meanings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if texts == ["Lives in Rome"]:
                memory.forget_user("alice")
            return super().embed_documents(texts)

    memory = Memory(db["memory"], ForgetsMeanwhile())
    chat = Chat(memory)
    chat.say("I live in Paris.")
    [fact] = memory.current_facts("alice")

    with pytest.raises(ValueError, match="has no current fact"):
        memory.correct("alice", fact.id, "Lives in Rome")
    with pytest.raises(ValueError, match="has no message"):
        extract(chat, fact.source)

    assert [name for name in db.list_collection_names() if db[name].count_documents({})] == []


def test_facts_of_a_forgotten_message_are_not_sent_to_the_embeddings(
    db: Database[Document],
) -> None:
    embedded: list[str] = []

    class Kept(Meanings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            embedded.extend(texts)
            return super().embed_documents(texts)

    memory = Memory(db["memory"], Kept())
    extractor = Held()
    chat, middleware = behind(memory, extractor)
    chat.say("I live in Paris.")
    assert extractor.entered.wait(30)

    memory.forget_user("alice")
    extractor.go.set()

    assert middleware.wait(30)
    assert embedded == []
    # What the list would hold otherwise.
    chat.say("I have a zebra.")
    assert middleware.wait(30) and embedded == ["Has a zebra"]


HUNG = """
import threading

from conftest import MONGODB_URI, Chat, ScriptedModel
from langchain.agents import create_agent
from pymongo import MongoClient

from agent_with_memory import Memory, UserMemoryMiddleware

entered = threading.Event()


def hangs(message, **context):
    entered.set()
    threading.Event().wait()


memory = Memory(MongoClient(MONGODB_URI)["agent_with_memory_test"]["memory"])
middleware = UserMemoryMiddleware(memory, hangs, background_extractors=1)
model = ScriptedModel(messages=iter(["ok"]))
agent = create_agent(model, [], middleware=[middleware], checkpointer=memory.saver())
agent.invoke({"messages": "Hello"}, memory.config("alice", "first"))
assert entered.wait(30) and not middleware.wait(0.1)
print("leaving")
"""


def test_an_extractor_that_hangs_does_not_keep_the_process_from_exiting(
    db: Database[Document],
) -> None:
    tests = str(Path(__file__).parent)
    ran = subprocess.run(
        [sys.executable, "-c", HUNG],
        env={**os.environ, "PYTHONPATH": tests},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert (ran.returncode, ran.stdout) == (0, "leaving\n"), ran.stderr


@pytest.mark.parametrize("by_hand", [True, False])
def test_no_error_of_a_background_extraction_or_a_retry_is_kept(
    memory: Memory, by_hand: bool
) -> None:
    chat, middleware = behind(memory, Flaky())
    done(chat, middleware, "I live in Paris.")
    if by_hand:
        assert middleware.extract_failed("alice")
    else:
        done(chat, middleware, "Hello")

    gc.collect()
    errors = (o for o in gc.get_objects() if issubclass(type(o), BaseException))
    assert not [error for error in errors if "cannot read" in str(error)]


def test_an_extractor_that_raises_more_than_an_exception_does_not_stop_later_work(
    memory: Memory, caplog: pytest.LogCaptureFixture
) -> None:
    def extractor(
        message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> Sequence[NewFact]:
        if "zebra" in message:
            raise SystemExit(message)
        return scripted_extractor(
            message, previous_reply=previous_reply, current_facts=current_facts
        )

    chat, middleware = behind(memory, extractor)
    chat.say("I have a zebra.")
    chat.say("I live in Paris.")

    assert middleware.wait(30), "the thread ended, and the rest was never done"
    assert texts(memory) == ["Lives in Paris"] and failed(memory) == ["I have a zebra."]
    assert "SystemExit" in caplog.text and "zebra" not in caplog.text

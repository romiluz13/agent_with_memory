"""Recall beyond the newest memories, on real search indexes."""

import gc
import logging
import time
from collections.abc import Iterator
from copy import deepcopy
from typing import Any, cast
from uuid import uuid4

import pytest
from bson import ObjectId
from conftest import (
    MONGODB_URI,
    Chat,
    Document,
    Meanings,
    down,
    profiled,
    turn_of,
    wait_for_search,
    wait_until,
)
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage, HumanMessage
from proxy import Proxy
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ExecutionTimeout, OperationFailure
from pymongo.monitoring import CommandListener
from pymongo.server_api import ServerApi

from agent_with_memory import Memory, NewFact, Receipt, Seen
from agent_with_memory.vectors import MadeHere

PICTURE = {"type": "image", "url": "https://example.com/cat.png"}


@pytest.fixture
def chat_with_vectors(chat: Chat, db: Database[Document]) -> Chat:
    return Chat(Memory(db["memory"], Meanings()))


@pytest.fixture
def new_collection(db: Database[Document]) -> Iterator[Collection[Document]]:
    """A collection without indexes, for tests that build their own. It is dropped afterwards."""
    collection = db[f"new_{uuid4().hex}"]
    yield collection
    collection.drop()


@pytest.fixture
def chat_without_indexes(chat: Chat, db: Database[Document]) -> Chat:
    return Chat(Memory(db["never_indexed"]))


def add_facts(
    chat: Chat, *texts: str, user: str = "alice", replaces: tuple[str, ...] = ()
) -> list[str]:
    """Have the user say something that holds all these facts. Gives their ids."""
    chat.use(lambda message, **context: [NewFact(text, replaces) for text in texts])
    chat.say("Remember this.", user, conversation="before")
    chat.use()
    return [fact.id for fact in reversed(chat.memory.current_facts(user)[: len(texts)])]


def add_messages(chat: Chat, *texts: str) -> None:
    """Store messages of alice without running a turn for each."""
    messages = [HumanMessage(text, id=str(ObjectId())) for text in texts]
    turn_of(chat.memory, conversation="before").remember(*messages)


def indexed(db: Database[Document], **values: Any) -> set[str]:
    """The ids that the text index finds for these values, however out of date it is."""
    filters = [{"equals": {"path": path, "value": value}} for path, value in values.items()]
    search = {"index": "memory_text", "compound": {"filter": filters}}
    return {document["_id"] for document in db["memory"].aggregate([{"$search": search}])}


def receipt(chat: Chat, user: str = "alice") -> Receipt:
    """What the last message of `chat.recalled` was sent with."""
    asked = [e for e in chat.memory.events(user, "asking") if e.role == "user"][-1]
    assert asked.receipt
    return asked.receipt


@pytest.mark.both_rankings
def test_an_old_relevant_fact_is_recalled_among_sixty_newer_ones(
    chat: Chat, chat_with_vectors: Chat, db: Database[Document]
) -> None:
    add_facts(chat_with_vectors, "Allergic to shellfish")
    add_facts(chat_with_vectors, *(f"Owns book {n}" for n in range(60)))
    wait_for_search(db)

    assert "Allergic to shellfish" in chat.recalled("Is there shellfish in it?")
    assert receipt(chat).search == "text"
    assert "Allergic to shellfish" not in chat.recalled("What about dinner?"), "no shared word"
    assert "Allergic to shellfish" in chat_with_vectors.recalled("What about dinner?")
    assert receipt(chat_with_vectors).search == "hybrid"


@pytest.mark.both_rankings
def test_what_may_not_be_recalled_does_not_crowd_out_what_may(
    chat: Chat, chat_with_vectors: Chat, db: Database[Document]
) -> None:
    """Each search holds back 60 better matches, more than it fetches, or the target is lost."""
    writer, crowd, target = chat_with_vectors, ["Dinner"] * 60, "Eats dinner in the rain"
    add_facts(writer, target)
    replaced = add_facts(writer, *crowd)
    add_facts(writer, *(f"Owns book {n}" for n in range(20)), replaces=tuple(replaced))
    add_facts(writer, *crowd, user="bob")
    add_messages(writer, *crowd)
    wait_for_search(db)

    by_word = chat.recalled("Dinner")
    by_meaning = chat_with_vectors.recalled("Paella")

    for recalled in (by_word, by_meaning):
        assert target in recalled
        assert "Dinner" not in recalled


@pytest.mark.parametrize(
    "change", [{"current": False}, {"user": "bob"}, {"kind": "event"}], ids=str
)
def test_a_result_that_is_out_of_date_is_matched_again(
    chat: Chat, db: Database[Document], change: Document
) -> None:
    [fact] = add_facts(chat, "Allergic to shellfish")
    add_facts(chat, *(f"Owns book {n}" for n in range(21)))  # So that there is a search also then.
    target = {"_id": fact}
    before = db["memory"].find_one(target)
    assert before

    for _ in range(5):
        db["memory"].replace_one(target, before)
        wait_for_search(db)
        assert any("shellfish" in text for text in chat.recalled("Any shellfish?"))

        db["memory"].update_one(target, {"$set": change})
        recalled = chat.recalled("Any shellfish?")

        assert not any("shellfish" in text for text in recalled)
        if target["_id"] in indexed(db, **{path: before[path] for path in change}):
            return
    pytest.fail("the index was never behind, so this showed nothing")


def test_facts_replaced_a_moment_ago_leave_no_gaps_in_what_is_found(
    chat: Chat, db: Database[Document]
) -> None:
    for user in ("alice", "bob", "carol", "dave", "erin"):
        add_facts(chat, *(f"Ate shellfish {n}" for n in range(20)), user=user)
        books = {f"Owns book {n}" for n in range(10)}
        add_facts(chat, *sorted(books), user=user)
        wait_for_search(db)
        first = set(chat.recalled("Shellfish", user)) - books
        assert len(first) == 10
        ids = tuple(f.id for f in chat.memory.current_facts(user) if f.text in first)

        add_facts(chat, "Went vegan", user=user, replaces=ids)
        second = set(chat.recalled("Shellfish", user)) - books - {"Went vegan"}

        assert len(second) == 10 and not first & second
        if indexed(db, user=user, current=True) >= set(ids):
            return
    pytest.fail("the index was never behind, so this showed nothing")


def test_recall_searches_for_every_message_of_the_turn(chat: Chat, db: Database[Document]) -> None:
    add_facts(chat, "Allergic to shellfish", "Afraid of dogs")
    add_facts(chat, *(f"Owns book {n}" for n in range(20)))
    wait_for_search(db)

    chat.say([HumanMessage("Any shellfish?"), HumanMessage("Any dogs?")], conversation="asking")

    assert "Allergic to shellfish" in chat.model.last_request
    assert "Afraid of dogs" in chat.model.last_request


def test_a_memory_that_is_both_new_and_a_match_is_sent_once(
    chat: Chat, db: Database[Document]
) -> None:
    add_facts(chat, *(f"Owns book {n}" for n in range(20)))
    [shellfish] = add_facts(chat, "Allergic to shellfish")
    wait_for_search(db)

    assert chat.recalled("Shellfish").count("Allergic to shellfish") == 1
    assert receipt(chat).search == "text"
    assert receipt(chat).facts[0] == Seen(shellfish, newest=1, found=1)
    assert len(receipt(chat).facts) == 20, "the place that it does not take twice is filled"


def test_the_receipt_is_stored_before_the_model_is_called(
    chat: Chat, db: Database[Document]
) -> None:
    old, *_ = add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    newest = [fact.id for fact in chat.memory.current_facts("alice")[:19]]
    wait_for_search(db)
    chat.use(replies=down())

    with pytest.raises(RuntimeError, match="the model is down"):
        chat.recalled("Shellfish")

    seen = [Seen(id, newest=place, found=None) for place, id in enumerate(newest, 1)]
    assert receipt(chat) == Receipt("text", (*seen, Seen(old, newest=None, found=1)))
    stored = db["memory"].find_one({"text": "Shellfish"})
    assert stored
    facts = [{"id": id, "newest": n, "found": None} for n, id in enumerate(newest, 1)]
    facts.append({"id": old, "newest": None, "found": 1})
    assert stored["receipt"] == {"search": "text", "facts": facts}


def test_recall_is_only_for_a_message_of_its_user(chat: Chat) -> None:
    chat.say("I live in Paris.")
    said, _ = chat.memory.events("alice", "first")

    with pytest.raises(ValueError, match="no message"):
        turn_of(chat.memory, "bob").recall([said.id])

    assert chat.memory.events("alice", "first")[0] == said


def test_the_newest_facts_are_read_through_an_index(chat: Chat, db: Database[Document]) -> None:
    add_facts(chat, *(f"Owns book {n}" for n in range(50)))
    replaced = add_facts(chat, *(f"Reads book {n}" for n in range(50)))
    add_facts(chat, "Stopped reading", replaces=tuple(replaced))
    add_facts(chat, *(f"Owns book {n}" for n in range(50)), user="bob")

    with profiled(db) as operations:
        assert len(chat.recalled()) == 20

    [newest] = [o for o in operations if o["command"].get("limit") == 21]
    assert newest["planSummary"].startswith("IXSCAN")
    assert newest["docsExamined"] == 21
    assert "hasSortStage" not in newest


def test_a_history_is_read_through_an_index(chat: Chat, db: Database[Document]) -> None:
    add_facts(chat, *(f"Owns book {n}" for n in range(100)))
    for city in ("Paris", "Rome", "Oslo"):
        chat.say(f"I live in {city}.")
    oslo = chat.memory.current_facts("alice")[0]

    with profiled(db) as operations:
        assert len(chat.memory.fact_history("alice", oslo.id)) == 3

    [history] = [o for o in operations if "$graphLookup" in str(o["command"])]
    assert history["docsExamined"] <= 3  # MongoDB 8.0 leaves out what `$graphLookup` reads.


def test_a_turn_reads_few_documents_of_a_long_history(chat: Chat, db: Database[Document]) -> None:
    replaced = add_facts(chat, *(f"Owns book {n}" for n in range(50)))
    add_facts(chat, "Sold all books", replaces=tuple(replaced))
    add_messages(chat, *(f"Hello {n}" for n in range(50)))

    with profiled(db) as operations:
        chat.say("I live in Paris.")

    # Not "getmore": that is MongoDB's search process, which follows every write.
    read = [o["docsExamined"] for o in operations if o["op"] == "query"]
    assert len(read) > 5 and max(read) <= 10


def test_there_are_two_search_indexes_and_creating_them_again_is_harmless(
    db: Database[Document],
) -> None:
    Memory(db["memory"], Meanings()).create_indexes()

    names = [index["name"] for index in db["memory"].list_search_indexes()]
    assert sorted(names) == ["memory_text", "memory_vector"]


def test_creating_indexes_does_not_return_before_all_are_ready(
    new_collection: Collection[Document],
) -> None:
    with pytest.raises(TimeoutError, match="memory_text, memory_vector"):
        Memory(new_collection, Meanings()).create_indexes(timeout=0)


@pytest.mark.made_by_mongodb
def test_a_refused_vector_index_leaves_search_by_words(
    chat: Chat, new_collection: Collection[Document], caplog: pytest.LogCaptureFixture
) -> None:
    memory = Memory(new_collection, "voyage-4")
    chat = Chat(memory)
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    assert "Allergic to shellfish" not in chat.recalled("Shellfish")
    assert receipt(chat).search == "unavailable"

    with pytest.raises(OperationFailure, match="voyage-4 not registered"):
        memory.create_indexes()
    assert [index["name"] for index in new_collection.list_search_indexes()] == ["memory_text"]
    Memory(new_collection).create_indexes()  # Only waits, because the index is there.

    assert "Allergic to shellfish" in chat.recalled("Shellfish")
    assert receipt(chat).search == "text"
    assert len(caplog.records) == 1, "the warning is given once"
    caplog.clear()
    Chat(Memory(new_collection, "voyage-4")).recalled("Shellfish")
    assert receipt(chat).search == "text", "the index that is not there was not asked"
    [warning] = caplog.records
    assert "by meaning" in warning.message and "memory_vector" in warning.message
    assert "by words" not in warning.message


def test_without_the_text_index_search_by_meaning_remains(
    chat: Chat, new_collection: Collection[Document], caplog: pytest.LogCaptureFixture
) -> None:
    chat = Chat(Memory(new_collection, Meanings()))
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    caplog.clear()
    Memory(new_collection, Meanings()).create_indexes()
    new_collection.drop_search_index("memory_text")
    wait_until(lambda: len(list(new_collection.list_search_indexes())) == 1)

    chat = Chat(Memory(new_collection, Meanings()))

    assert "Allergic to shellfish" in chat.recalled("Dinner")
    assert receipt(chat).search == "vector"
    [warning] = caplog.records
    assert "by words" in warning.message and "memory_text" in warning.message
    assert "by meaning" not in warning.message


def test_without_indexes_the_newest_facts_are_recalled_and_one_warning_says_so(
    chat_without_indexes: Chat, caplog: pytest.LogCaptureFixture
) -> None:
    add_facts(chat_without_indexes, "Allergic to shellfish")
    add_facts(chat_without_indexes, *(f"Owns book {n}" for n in range(20)))

    books = [f"Owns book {n}" for n in reversed(range(20))]
    assert chat_without_indexes.recalled("Shellfish") == books

    assert receipt(chat_without_indexes).search == "unavailable"
    [warning] = caplog.records
    assert warning.levelno == logging.WARNING
    assert "memory_text" in warning.message and "create_indexes()" in warning.message


def test_a_mongodb_that_refuses_to_list_search_indexes_does_not_end_the_turn(
    chat: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    """The strict Stable API has no search, so the refusal is MongoDB's own."""
    api = ServerApi("1", strict=True)
    with MongoClient[Document](MONGODB_URI, server_api=api) as client:
        with pytest.raises(OperationFailure, match="listSearchIndexes"):
            list(client[db.name]["memory"].list_search_indexes())
        chat = Chat(Memory(client[db.name]["memory"]))
        add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))

        assert len(chat.recalled("Shellfish")) == 20
        assert receipt(chat).search == "unavailable"

    [warning] = caplog.records
    assert "create_indexes()" in warning.message


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (13, "not authorized to execute command { pipeline: [ { $listSearchIndexes: {} } ] }"),
        (8000, "user is not allowed to do action [listSearchIndexes] on [app.memory]"),
    ],
    ids=["MongoDB", "Atlas"],
)
def test_a_user_who_may_not_list_search_indexes_still_searches(
    chat: Chat,
    db: Database[Document],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    code: int,
    message: str,
) -> None:
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    wait_for_search(db)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise OperationFailure(message, code)

    monkeypatch.setattr(Collection, "list_search_indexes", refuse)
    chat = Chat(Memory(db["memory"]))
    caplog.clear()

    assert "Allergic to shellfish" in chat.recalled("Shellfish")
    assert "Allergic to shellfish" in chat.recalled("Shellfish")

    assert receipt(chat).search == "text"
    [warning] = caplog.records
    assert warning.message == (
        "This user may not list search indexes, so nobody can tell whether they are ready"
    )


def test_atlas_refusing_something_else_is_not_taken_for_the_list_of_indexes(
    chat: Chat,
    db: Database[Document],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise OperationFailure("user is not allowed to do action [find] on [app.memory]", 8000)

    monkeypatch.setattr(Collection, "list_search_indexes", refuse)
    chat = Chat(Memory(db["memory"]))
    caplog.clear()

    chat.recalled("Shellfish")

    assert receipt(chat).search == "unavailable"
    [warning] = caplog.records
    assert "create_indexes()" in warning.message


@pytest.mark.both_rankings
def test_with_indexes_there_is_no_warning(
    chat_with_vectors: Chat, caplog: pytest.LogCaptureFixture
) -> None:
    add_facts(chat_with_vectors, *(f"Owns book {n}" for n in range(21)))  # So that it searches.
    chat_with_vectors.use(replies=[""])

    chat_with_vectors.say(HumanMessage([PICTURE]), conversation="asking")
    assert receipt(chat_with_vectors).search == "unused"
    chat_with_vectors.use()
    chat_with_vectors.say("Shellfish?! $user {} \" ' : * ~ AND (")

    assert caplog.records == []


@pytest.mark.parametrize("pasted", ["Shellfish {}", "{} shellfish"], ids=["first", "last"])
def test_a_very_long_message_is_searched_by_its_beginning_and_its_end(
    chat: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture, pasted: str
) -> None:
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    wait_for_search(db)

    message = pasted.format(" ".join(f"word{n}" for n in range(2000)))

    assert "Allergic to shellfish" in chat.recalled(message)
    assert caplog.records == []


class Down(Meanings):
    """An embedding provider that does not answer."""

    def embed_query(self, text: str) -> list[float]:
        raise ConnectionError("the embedding provider is down")


def test_when_embeddings_fail_nothing_is_lost_and_text_search_still_recalls(
    chat: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    chat = Chat(Memory(db["memory"], Down()))
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    wait_for_search(db)

    assert "Allergic to shellfish" in chat.recalled("Shellfish")
    assert not chat.memory.events("alice", "before")[0].extraction_failed
    assert "only text search will find what is stored now" in caplog.text
    assert "this turn has only text search" in caplog.text


class Slow(Meanings):
    """Takes longer for a fact than a call may wait for MongoDB."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        time.sleep(1.5)
        return super().embed_documents(texts)


def test_a_fact_is_stored_however_long_its_vector_takes(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agent_with_memory.time_limits.PATIENCE", 1)
    chat = Chat(Memory(db["memory"], Slow()))

    chat.say("I live in Paris.")

    assert [fact.text for fact in chat.memory.current_facts("alice")] == ["Lives in Paris"]
    assert not chat.memory.events("alice", "first")[0].extraction_failed


class TooShort(Meanings):
    """Another model, whose vectors do not fit the index."""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(text)[:2]


@pytest.mark.both_rankings
def test_when_vector_search_fails_text_search_still_recalls(
    chat: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
    wait_for_search(db)
    chat = Chat(Memory(db["memory"], TooShort()))

    assert "Allergic to shellfish" in chat.recalled("Shellfish")
    assert receipt(chat).search == "text"
    assert "3 dimensions" in caplog.text


def test_when_all_search_fails_the_turn_goes_on_with_the_newest_facts(
    chat_with_vectors: Chat, caplog: pytest.LogCaptureFixture
) -> None:
    too_long_to_index = "a" * 40_000
    books = (f"Owns book {n}" for n in range(20))
    add_facts(chat_with_vectors, "Allergic to shellfish", *books, user=too_long_to_index)

    assert len(chat_with_vectors.recalled("Shellfish", too_long_to_index)) == 20
    assert receipt(chat_with_vectors, too_long_to_index).search == "unavailable"
    assert "indexed as token" in caplog.text


class Commands(CommandListener):
    """Keeps every command sent to MongoDB."""

    def __init__(self) -> None:
        self.sent: list[Any] = []

    def started(self, event: Any) -> None:
        self.sent.append(deepcopy(event.command))

    def succeeded(self, event: Any) -> None: ...

    def failed(self, event: Any) -> None: ...


def test_a_search_whose_index_is_not_ready_is_not_tried(chat: Chat, db: Database[Document]) -> None:
    """MongoDB sometimes answers with an error while it builds an index, and then all would fail."""
    commands = Commands()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        chat = Chat(Memory(client[db.name]["never_indexed"], Meanings()))
        add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
        assert len(chat.recalled("Shellfish")) == 20

    assert "aggregate" in str(commands.sent), "the listener is blind"
    assert "$search" not in str(commands.sent) and "$vectorSearch" not in str(commands.sent)


@pytest.mark.made_by_mongodb
def test_the_name_of_a_model_leaves_the_embedding_to_mongodb(
    chat: Chat, db: Database[Document], new_collection: Collection[Document]
) -> None:
    """Checks what is sent. That MongoDB then embeds and finds the text needs a key to show."""
    commands = Commands()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        with pytest.raises(OperationFailure, match="voyage-4 not registered"):
            Memory(client[db.name][new_collection.name], "voyage-4").create_indexes()
        # The vector index here is ready, but was not made for this, so MongoDB refuses the query.
        chat = Chat(Memory(client[db.name]["memory"], "voyage-4"))
        add_facts(chat, "Allergic to shellfish", *(f"Owns book {n}" for n in range(20)))
        assert len(chat.recalled("What about dinner?")) == 20
        assert receipt(chat).search == "text"

    created = [command for command in commands.sent if "createSearchIndexes" in command]
    [vector] = created[-1]["indexes"]
    assert (vector["name"], vector["type"]) == ("memory_vector", "vectorSearch")
    assert vector["definition"] == {
        "fields": [
            {"type": "autoEmbed", "modality": "text", "path": "statement", "model": "voyage-4"},
            {"type": "filter", "path": "kind"},
            {"type": "filter", "path": "user"},
            {"type": "filter", "path": "current"},
        ]
    }
    [search] = [  # The words are then asked by themselves.
        c["pipeline"][0]
        for c in commands.sent
        if "What about dinner?" in str(c) and "$rankFusion" in str(c)
    ]
    assert search["$rankFusion"]["input"]["pipelines"]["vector"] == [
        {
            "$vectorSearch": {
                "index": "memory_vector",
                "path": "statement",
                "query": {"text": "What about dinner?"},
                "filter": {"kind": "fact", "user": "alice", "current": True},
                "exact": True,
                "limit": 50,
            }
        }
    ]
    assert not list(db["memory"].find({"embedding": {"$exists": True}}))


@pytest.mark.parametrize(
    ("embeddings", "read"),
    [
        (None, {"statement"}),
        (Meanings(), {"statement", "embedding"}),
        ("voyage-4", {"statement"}),
    ],
    ids=["words only", "vectors made here", "vectors made by MongoDB"],
)
def test_only_facts_have_what_the_search_indexes_read(
    db: Database[Document],
    new_collection: Collection[Document],
    embeddings: Embeddings | str | None,
    read: set[str],
) -> None:
    """MongoDB would index, or embed and charge for, every message that has one of these fields."""
    commands = Commands()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        memory = Memory(client[db.name][new_collection.name], embeddings)
        with pytest.raises((TimeoutError, OperationFailure)):  # Without a key it is refused.
            memory.create_indexes(timeout=0)
        Chat(memory).say("I live in Paris.")

    indexes = [
        index["definition"]
        for command in commands.sent
        for index in command.get("indexes", [])
        if "createSearchIndexes" in command
    ]
    text = {
        path
        for index in indexes
        for path, field in index.get("mappings", {}).get("fields", {}).items()
        if field["type"] == "string"
    }
    vectors = {f["path"] for i in indexes for f in i.get("fields", []) if f["type"] != "filter"}
    assert text | vectors == read
    kinds = {path: new_collection.distinct("kind", {path: {"$exists": True}}) for path in read}
    assert kinds == {path: ["fact"] for path in read}


def test_no_search_finds_a_message_or_a_reply(
    chat_with_vectors: Chat, db: Database[Document]
) -> None:
    chat_with_vectors.use(replies=["Paris is nice."])
    chat_with_vectors.say("I live in Paris.")
    wait_for_search(db)

    everywhere = {"index": "memory_text", "text": {"query": "Paris", "path": {"wildcard": "*"}}}
    nearest = {"path": "embedding", "queryVector": [1.0, 1.0, 1.0], "exact": True, "limit": 9}
    of_alice = {"index": "memory_vector", "filter": {"user": "alice"}, **nearest}
    for search in ({"$search": everywhere}, {"$vectorSearch": of_alice}):
        assert [found["kind"] for found in db["memory"].aggregate([search])] == ["fact"]


class Counting(Meanings):
    """Notes each text that is to be searched with."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return super().embed_query(text)


def test_up_to_twenty_facts_are_all_sent_and_nothing_is_searched(db: Database[Document]) -> None:
    commands, vectors = Commands(), Counting()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        chat = Chat(Memory(client[db.name]["memory"], vectors))
        add_facts(chat, *(f"Owns book {n}" for n in range(20)))
        wait_for_search(db)
        commands.sent.clear()
        vectors.queries.clear()

        assert chat.recalled("Shellfish") == [f"Owns book {n}" for n in reversed(range(20))]

        assert receipt(chat).search == "unused"
        assert [fact.newest for fact in receipt(chat).facts] == list(range(1, 21))
    assert "insert" in str(commands.sent) or "update" in str(commands.sent), "the listener is blind"
    for unwanted in ("$search", "$vectorSearch", "listSearchIndexes"):
        assert unwanted not in str(commands.sent)
    assert vectors.queries == []


def test_beyond_twenty_facts_up_to_ten_are_found_and_the_newest_fill_up_to_twenty(
    chat: Chat, db: Database[Document]
) -> None:
    add_facts(chat, "Allergic to shellfish", "Afraid of dogs")
    add_facts(chat, *(f"Owns book {n}" for n in range(19)))
    wait_for_search(db)

    one_found = chat.recalled("Shellfish")
    none_found = chat.recalled("Anything")

    books = [f"Owns book {n}" for n in reversed(range(19))]
    assert one_found == [*books, "Allergic to shellfish"], "never fewer than with 20"
    assert len(none_found) == 20 and none_found[:19] == books
    assert receipt(chat).search == "text"


def test_what_is_found_stays_and_the_newest_give_way(chat: Chat, db: Database[Document]) -> None:
    add_facts(chat, *(f"Ate shellfish {n}" for n in range(12)))
    add_facts(chat, *(f"Owns book {n}" for n in range(30)))
    wait_for_search(db)

    recalled = chat.recalled("Shellfish")

    assert recalled[:10] == [f"Owns book {n}" for n in reversed(range(20, 30))]
    assert len(recalled) == 20
    assert all(fact.startswith("Ate shellfish") for fact in recalled[10:])
    assert [fact.found for fact in receipt(chat).facts[10:]] == list(range(1, 11))


def test_missing_indexes_are_logged_in_the_first_turn_of_a_process(
    chat_without_indexes: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    commands = Commands()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        chat = Chat(Memory(client[db.name]["never_indexed"]))
        chat.say("Hello")
        [warning] = caplog.records
        assert "create_indexes()" in warning.message
        commands.sent.clear()

        chat.say("Hello again")

    assert "listSearchIndexes" not in str(commands.sent)
    assert len(caplog.records) == 1


BOOKS = [f"Owns book {n}" for n in range(20)]


@pytest.mark.parametrize("cut", [False, True], ids=["hung", "cut"])
def test_a_search_that_hangs_or_is_cut_off_counts_as_unavailable_after_one_time_limit(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch, cut: bool
) -> None:
    """The limit is for both tries together: by words and meaning, and then by words alone."""
    monkeypatch.setattr("agent_with_memory.time_limits.SEARCH_PATIENCE", 2)
    with Proxy() as proxy, MongoClient[Document](proxy.uri) as client:
        chat = Chat(Memory(client[db.name]["memory"], Meanings()))
        add_facts(chat, "Allergic to shellfish", *BOOKS)
        wait_for_search(db)
        proxy.fail(b"$search", cut=cut)  # In both tries.
        started = time.monotonic()

        recalled = chat.recalled("Shellfish")

        assert time.monotonic() - started < 3.5, "two limits of 2 seconds would take 4"
        assert proxy.failed
        assert recalled == BOOKS[::-1]
        assert receipt(chat).search == "unavailable"


def test_a_hung_look_for_the_indexes_does_not_hold_the_turn(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agent_with_memory.time_limits.SEARCH_PATIENCE", 1)
    with Proxy() as proxy, MongoClient[Document](proxy.uri) as client:
        chat = Chat(Memory(client[db.name]["memory"]))
        proxy.fail(b"$listSearchIndexes")
        started = time.monotonic()

        result = chat.say("Hello")

        assert time.monotonic() - started < 3
        assert proxy.failed
        assert result["messages"][-1].text == "ok"


def test_a_search_that_failed_in_a_turn_keeps_no_words_after_the_user_is_forgotten(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error that is kept holds, by its traceback, the messages of the turn that it was in."""
    words = f"zq{uuid4().hex}"
    monkeypatch.setattr("agent_with_memory.search.logger.disabled", True)  # pytest keeps records.
    memory = Memory(db["memory"])

    searched: list[object] = []

    def refused(*args: object) -> list[Document]:
        searched.append(args)
        raise OperationFailure("refused", 13)

    monkeypatch.setattr(memory._search, "_run", refused)
    chat = Chat(memory)
    add_facts(chat, *BOOKS, "Owns a last book")  # More than are sent, so that it searches.
    chat.say(f"My boat is {words}.")
    assert searched, "nothing was searched, so no error could have been kept"
    del chat
    memory.forget_user("alice")
    gc.collect()

    # By type, because `isinstance` asks a weak proxy, which may be dead.
    messages = (o for o in gc.get_objects() if issubclass(type(o), BaseMessage))
    held = [o for o in messages if words in str(cast(BaseMessage, o).content)]

    assert held == []


class SlowQuery(Meanings):
    """Takes longer for a message than a search may."""

    def embed_query(self, text: str) -> list[float]:
        time.sleep(1.5)
        return super().embed_query(text)


@pytest.mark.both_rankings
def test_the_time_for_the_vector_is_not_taken_from_the_search(
    chat: Chat, db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agent_with_memory.time_limits.SEARCH_PATIENCE", 1)
    add_facts(chat, "Allergic to shellfish", *BOOKS)
    wait_for_search(db)
    chat = Chat(Memory(db["memory"], SlowQuery()))

    assert "Allergic to shellfish" in chat.recalled("Shellfish")
    assert receipt(chat).search == "hybrid"


@pytest.mark.parametrize("command", [b"", b"current_since"], ids=["from the start", "at recall"])
def test_when_all_of_mongodb_is_away_the_turn_fails(db: Database[Document], command: bytes) -> None:
    # Long enough to connect again after a cut, so that only the command that is cut fails.
    with (
        Proxy() as proxy,
        MongoClient[Document](proxy.uri, serverSelectionTimeoutMS=3000) as client,
    ):
        chat = Chat(Memory(client[db.name]["memory"]))
        chat.say("Hello")
        proxy.fail(command, cut=True)
        calls = len(chat.model.requests)

        with pytest.raises(ConnectionFailure):
            chat.say("Are you there?")

        assert len(chat.model.requests) == calls


def time_out(*_: Any, **__: Any) -> Any:
    """As MongoDB answers when the time of a command is over, which is an `OperationFailure` too."""
    raise ExecutionTimeout("operation exceeded time limit", 50)


def test_a_look_that_ran_out_of_time_is_not_taken_for_a_mongodb_without_search(
    chat: Chat,
    db: Database[Document],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """And a turn that searches looks again, though one with nothing to search does not."""
    add_facts(chat, "Allergic to shellfish", *BOOKS)
    wait_for_search(db)
    chat = Chat(Memory(db["memory"]))
    with monkeypatch.context() as patched:
        patched.setattr(Collection, "list_search_indexes", time_out)
        chat.say("Hello", user="bob")
        assert "Could not look" in caplog.text
        assert "create_indexes" not in caplog.text

        chat.say("Hello", user="bob")
        assert caplog.text.count("Could not look") == 1, "tried once with nothing to search"

    assert "Allergic to shellfish" in chat.recalled("Shellfish")
    assert receipt(chat).search == "text"


def test_a_picture_in_the_first_turn_does_not_skip_the_look(
    db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    chat = Chat(Memory(db["never_indexed"]))
    add_facts(chat, "Allergic to shellfish", *BOOKS)
    caplog.clear()
    chat = Chat(Memory(db["never_indexed"]))

    chat.say(HumanMessage([PICTURE]))

    [warning] = caplog.records
    assert "create_indexes()" in warning.message


class Echoes(Meanings):
    """An embeddings provider whose error repeats what it was sent."""

    def embed_query(self, text: str) -> list[float]:
        raise ConnectionError(f"cannot embed {text}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise ConnectionError(f"cannot embed {texts}")


@pytest.mark.parametrize("what", ["a fact", "a message"])
def test_an_embeddings_error_is_logged_by_its_type_only(
    what: str, caplog: pytest.LogCaptureFixture
) -> None:
    vectors = MadeHere(Echoes())

    if what == "a fact":
        vectors.add_to([{"statement": "I am allergic to PEANUTS"}])
    else:
        assert vectors.query("I am allergic to PEANUTS") is None

    assert "ConnectionError" in caplog.text and "PEANUTS" not in caplog.text


def test_search_is_by_words_and_meaning_or_says_why_not(
    chat_with_vectors: Chat, db: Database[Document], caplog: pytest.LogCaptureFixture
) -> None:
    """Holds on a real MongoDB 8.0 as well, whose refusal the other tests only imitate."""
    add_facts(chat_with_vectors, "Allergic to shellfish", *BOOKS)
    wait_for_search(db)

    assert "Allergic to shellfish" in chat_with_vectors.recalled("Shellfish")

    said = [r.message for r in caplog.records if r.name == "agent_with_memory.search"]
    if receipt(chat_with_vectors).search == "hybrid":
        assert said == []
    else:
        assert receipt(chat_with_vectors).search == "text"
        assert len(said) == 1 and "$rankFusion" in said[0]


def test_a_refusal_of_one_ranking_is_logged_as_any_failure(
    chat: Chat,
    db: Database[Document],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregate = Collection.aggregate

    def refuses(collection: Any, pipeline: list[Document], *args: Any, **kwargs: Any) -> Any:
        if "$search" in pipeline[0]:
            raise OperationFailure("refused", 224, {"codeName": "QueryFeatureNotAllowed"})
        return aggregate(collection, pipeline, *args, **kwargs)

    add_facts(chat, "Allergic to shellfish", *BOOKS)
    wait_for_search(db)
    monkeypatch.setattr(Collection, "aggregate", refuses)

    chat.recalled("Shellfish")

    assert receipt(chat).search == "unavailable"
    assert "Search by text failed" in caplog.text and "$rankFusion" not in caplog.text


def test_one_ranking_runs_by_itself_and_the_best_comes_first(db: Database[Document]) -> None:
    """MongoDB 8.0 may refuse `$rankFusion`, and one ranking needs none."""
    commands = Commands()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        chat = Chat(Memory(client[db.name]["memory"]))
        add_facts(chat, "Likes shellfish", "Allergic to shellfish and peanuts")
        add_facts(chat, *BOOKS)
        wait_for_search(db)

        recalled = chat.recalled("Shellfish or peanuts?")

    assert recalled[-2:] == ["Allergic to shellfish and peanuts", "Likes shellfish"]
    assert "$search" in str(commands.sent), "the listener is blind"
    assert "$rankFusion" not in str(commands.sent)


class Counted(Meanings):
    """Keeps every text that a vector is asked for."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return super().embed_query(text)


def test_where_the_rankings_cannot_be_joined_search_goes_by_words_and_says_so_once(
    db: Database[Document], fusion_refused: None, caplog: pytest.LogCaptureFixture
) -> None:
    embeddings = Counted()
    chat = Chat(Memory(db["memory"], embeddings))
    add_facts(chat, "Allergic to shellfish", *BOOKS)
    wait_for_search(db)
    embeddings.queries.clear()

    for _ in range(3):
        assert "Allergic to shellfish" in chat.recalled("Shellfish")
        assert receipt(chat).search == "text"

    [record] = [r for r in caplog.records if r.name == "agent_with_memory.search"]
    assert "$rankFusion" in record.message and not record.exc_info
    assert embeddings.queries == ["Shellfish"], "no vector is made that could not be used"

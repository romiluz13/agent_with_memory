"""The command that tells an adopter whether the promises hold, on their database and setup."""

import json
import os
import re
import signal
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Sequence, Set
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from bson import ObjectId
from bson.binary import UUID_SUBTYPE, Binary
from conftest import MONGODB_URI, Chat, Document, Meanings, profiled, wait_until
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import START, MessagesState, StateGraph
from langsmith import Client, tracing_context
from proxy import Proxy
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import AutoReconnect, ExecutionTimeout, OperationFailure, PyMongoError
from pymongo.operations import SearchIndexModel

import agent_with_memory
from agent_with_memory import Fact, Forgotten, Memory, Preview
from agent_with_memory.check import check
from agent_with_memory.documents import to_fact
from agent_with_memory.memory import INDEX_KEYS
from agent_with_memory.middleware import Recalls
from agent_with_memory.raw_look import places_holding
from agent_with_memory.search import Search
from agent_with_memory.thread_ids import make_thread_id
from agent_with_memory.thread_keys import ThreadKeys
from agent_with_memory.turn import Turn
from agent_with_memory.vectors import MadeHere

# How the line about a search that the server refused begins.
REFUSED = "memory_text: OperationFailure, Unauthorized. "
type Break = Callable[[Memory, pytest.MonkeyPatch], None]
# The user document of someone whose forget was not finished.
MARKED = {"_id": {"user": "carol"}, "kind": "user", "key": str(ObjectId()), "threads_left": True}
PROMISES = [
    "mongodb",
    "indexes",
    "unfinished-deletes",
    "threads",
    "recall",
    "second-user",
    "replaced",
    "search",
    "forgotten",
    "cleanup",
]


def lines(printed: str) -> dict[str, tuple[str, str]]:
    """The verdict and the detail of each line of a promise, by its name."""
    found = re.findall(r"^(PASS|FAIL|UNKNOWN) +([\w-]+): (.*)$", printed, re.MULTILINE)
    return {name: (verdict, detail) for verdict, name, detail in found}


@pytest.fixture
def a_patient_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The verdicts are tested here, not how soon MongoDB's search index follows."""
    monkeypatch.setattr("agent_with_memory.check.SEARCH_WAIT", 60)


def run(memory: Memory, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, str], str]:
    capsys.readouterr()
    code = check(memory)
    printed = capsys.readouterr().out
    return code, {name: verdict for name, (verdict, _) in lines(printed).items()}, printed


def used(db: Database[Document]) -> Memory:
    """A Memory of an app that has had one turn, as the guides ask."""
    memory = Memory(db["memory"], Meanings())
    Chat(memory).say("I live in Paris.")
    return memory


def all_documents(db: Database[Document]) -> list[str]:
    names = ("memory", "checkpoints", "checkpoint_writes")
    return sorted(repr(document) for name in names for document in db[name].find())


@pytest.mark.usefixtures("a_patient_check")
def test_every_promise_passes_on_a_healthy_setup_and_the_check_leaves_no_trace(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = used(db)
    before = all_documents(db)

    code, verdicts, printed = run(memory, capsys)

    assert verdicts == dict.fromkeys(PROMISES, "PASS"), printed
    assert list(verdicts) == PROMISES
    assert code == 0
    assert all_documents(db) == before, "its users are removed, and the app's are as they were"
    assert "Paris" not in printed and "alice" not in printed
    assert "Not tried:" in printed and "Cannot be seen from here:" in printed
    assert "files that other middleware or tools write" in printed


def test_a_check_called_from_python_leaves_the_apps_search_as_it_was(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = used(db)
    before = dict(vars(memory._search))

    run(memory, capsys)

    assert vars(memory._search) == before, "the app's object would go on noting its errors"


@pytest.mark.usefixtures("a_patient_check")
@pytest.mark.parametrize("known", [False, True], ids=["found by the check", "known from a turn"])
def test_where_the_rankings_cannot_be_joined_the_search_line_says_by_words(
    db: Database[Document], fusion_refused: None, capsys: pytest.CaptureFixture[str], known: bool
) -> None:
    memory = used(db)
    memory._search._joins = not known

    _, verdicts, printed = run(memory, capsys)

    verdict, detail = lines(printed)["search"]
    assert (verdicts["search"], verdict) == ("PASS", "PASS"), printed
    assert "by words" in detail and "$rankFusion" in detail
    assert memory._search._joins is not known, "the check learns nothing for the app"


@pytest.mark.parametrize("code", [6, 50])
def test_a_joined_search_that_fails_is_not_called_a_search_by_meaning(
    db: Database[Document],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    code: int,
) -> None:
    aggregate = Collection.aggregate

    def fails(collection: Any, pipeline: list[Document], *args: Any, **kwargs: Any) -> Any:
        if "$rankFusion" in pipeline[0]:
            raise OperationFailure("failed", code)
        return aggregate(collection, pipeline, *args, **kwargs)

    memory = used(db)
    monkeypatch.setattr(Collection, "aggregate", fails)

    _, verdicts, printed = run(memory, capsys)

    assert verdicts["search"] == "UNKNOWN", printed


def test_the_scan_names_every_place_of_one_user_that_holds_a_text(
    db: Database[Document],
) -> None:
    memory = used(db)
    Chat(memory).say("I have a cat.", user="bob")

    places = places_holding(memory, "alice", "Paris")

    assert places == {
        "memory.text",
        "memory.statement",
        "checkpoints.checkpoint",
        "checkpoint_writes.value",
    }
    assert places_holding(memory, "bob", "Paris") == set()


# A broken variant for each promise: the check says FAIL, and for that one by its name.


def only_for_the_checks_users(user: str) -> bool:
    return user.startswith("agent-with-memory-check-")


def refused(*args: object, **kwargs: object) -> None:
    # As a server refuses: its own text may hold what a user said, its name of the error does not.
    said = {"codeName": "Unauthorized", "errmsg": "refused: Paris"}
    raise OperationFailure("refused: Paris", 13, said)


def lost(*args: object, **kwargs: object) -> None:
    raise AutoReconnect("connection closed, Paris")


def an_index_is_missing(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    there = memory._collection.index_information()
    there.pop("source_1")
    patch.setattr(memory._collection, "index_information", lambda: there)


def a_search_index_is(status: str) -> Break:
    def patched(memory: Memory, patch: pytest.MonkeyPatch) -> None:
        found = list(memory._collection.list_search_indexes())
        found = [{**index, "status": status, "queryable": False} for index in found]
        patch.setattr(memory._collection, "list_search_indexes", lambda: found)

    return patched


def the_search_indexes_were_never_made(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(memory._collection, "list_search_indexes", lambda: [])


def a_forget_that_was_not_finished_cannot_be(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    memory._collection.insert_one(MARKED)
    clear = ThreadKeys.clear

    def refusing(keys: ThreadKeys, user: str) -> None:
        if not only_for_the_checks_users(user):
            refused()
        clear(keys, user)

    patch.setattr(ThreadKeys, "clear", refusing)


def no_fact_can_be_saved(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(Turn, "set_facts", refused)


def a_thread_has_no_key(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    database = memory._collection.database
    plain = MongoDBSaver(database.client, database.name, "checkpoints", "checkpoint_writes")
    state = StateGraph(MessagesState).add_node("say", lambda state: {})
    graph = state.add_edge(START, "say").compile(checkpointer=plain)
    graph.invoke({"messages": [HumanMessage("Paris")]}, memory.config("carol", "first"))


def recall_is_replaced_by(
    also: Callable[[Turn], Iterable[Document]] | None,
) -> Break:
    def patched(memory: Memory, patch: pytest.MonkeyPatch) -> None:
        recall = Turn.recall

        def broken(turn: Turn, asked: Sequence[str], history: Set[str]) -> Recalls:
            chosen, past = recall(turn, asked, history)
            return ([*chosen, *map(to_fact, also(turn))] if also else []), past

        patch.setattr(Turn, "recall", broken)

    return patched


def everyones_current_facts(turn: Turn) -> Iterable[Document]:
    return turn._collection.find({"kind": "fact", "current": True, "user": {"$ne": turn._user}})


def the_users_replaced_facts(turn: Turn) -> Iterable[Document]:
    return turn._collection.find({"kind": "fact", "current": False, "user": turn._user})


def one_thread_for_every_conversation(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    """And nothing recalled, so only the thread brings the fact along."""
    config = memory.config
    patch.setattr(memory, "config", lambda user, conversation: config(user, "one"))
    recall_is_replaced_by(None)(memory, patch)


def a_second_user_is_shown_what_is_not_sent(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    current_facts = memory.current_facts

    def leaking(user: str) -> list[Fact]:
        if not user.endswith("-b"):
            return current_facts(user)
        return [to_fact(f) for f in memory._collection.find({"kind": "fact", "current": True})]

    patch.setattr(memory, "current_facts", leaking)


def a_second_user_is_sent_what_is_not_shown(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    """The second user's turn goes on in the first one's thread, and stores nothing of it."""
    config = memory.config

    def shared(user: str, conversation: str) -> Any:
        return config(re.sub("-b$", "-a", user), conversation)

    patch.setattr(memory, "config", shared)


def the_new_fact_is_not_sent(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    recall = Turn.recall

    def without(turn: Turn, asked: Sequence[str], history: Set[str]) -> Recalls:
        facts, past = recall(turn, asked, history)
        return [f for f in facts if not f.text.startswith("My boat is now")], past

    patch.setattr(Turn, "recall", without)


def an_index_is(**option: Any) -> Break:
    """An option with which our queries cannot use it."""

    def patched(memory: Memory, patch: pytest.MonkeyPatch) -> None:
        there = memory._collection.index_information()
        there["source_1"] = {**there["source_1"], **option}
        patch.setattr(memory._collection, "index_information", lambda: there)

    return patched


def no_old_thread_is_deleted(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    """Without an error, at the forget and at the second try."""
    clear = ThreadKeys.clear

    def nothing(keys: ThreadKeys, user: str) -> None:
        if not only_for_the_checks_users(user) or keys.is_leaving(user):
            clear(keys, user)

    patch.setattr(ThreadKeys, "clear", nothing)


def the_database_refuses_the_search(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(memory._search, "_run", refused)


class NoQueries(Meanings):
    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError(f"refused: {text}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return Meanings().embed_documents(texts)


class NoDocuments(Meanings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError(f"refused: {texts}")


def embeddings_are(kind: type[Meanings]) -> Break:
    def patched(memory: Memory, patch: pytest.MonkeyPatch) -> None:
        patch.setattr(memory._search, "_vectors", MadeHere(kind()))

    return patched


def a_forget_leaves(
    planted: Callable[[str, str], tuple[str, Document]], *, replaced: bool = False
) -> Break:
    """A forget that does its work, and then leaves one copy of the text behind."""

    def patched(memory: Memory, patch: pytest.MonkeyPatch) -> None:
        forget = memory.forget

        def leaking(user: str, preview: Preview, keep: Any) -> Forgotten:
            forgotten = forget(user, preview, keep)
            fact = preview.replaced[0] if replaced else preview.fact
            assert fact
            collection, document = planted(user, fact.text)
            memory._collection.database[collection].insert_one(document)
            return forgotten

        patch.setattr(memory, "forget", leaking)

    return patched


def in_a_checkpoint(user: str, text: str) -> tuple[str, Document]:
    thread = make_thread_id(user, "old") + str(ObjectId())
    return "checkpoints", {"thread_id": thread, "checkpoint": Binary(text.encode())}


def in_an_event(user: str, text: str) -> tuple[str, Document]:
    said = {"_id": str(ObjectId()), "kind": "event", "user": user, "conversation": "old"}
    return "memory", {**said, "text": text}


def in_a_fact(user: str, text: str) -> tuple[str, Document]:
    fact = {"_id": str(ObjectId()), "kind": "fact", "user": user, "current": False}
    return "memory", {**fact, "statement": text}


def checkpoints_cannot_be_deleted(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    clear = ThreadKeys.clear

    def refusing(keys: ThreadKeys, user: str) -> None:
        if only_for_the_checks_users(user) and not keys.is_leaving(user):
            refused()
        clear(keys, user)

    patch.setattr(ThreadKeys, "clear", refusing)


def a_user_cannot_be_removed(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(memory, "forget_user", lambda user: None)


@pytest.mark.parametrize(
    ("promise", "breaks"),
    [
        ("indexes", an_index_is_missing),
        ("indexes", a_search_index_is("FAILED")),
        ("indexes", a_search_index_is("STALE")),
        ("indexes", a_search_index_is("DOES_NOT_EXIST")),
        ("indexes", the_search_indexes_were_never_made),
        ("unfinished-deletes", a_forget_that_was_not_finished_cannot_be),
        ("threads", a_thread_has_no_key),
        ("recall", recall_is_replaced_by(None)),
        ("recall", one_thread_for_every_conversation),
        ("recall", no_fact_can_be_saved),
        ("second-user", recall_is_replaced_by(everyones_current_facts)),
        ("replaced", recall_is_replaced_by(the_users_replaced_facts)),
        ("search", the_database_refuses_the_search),
        ("search", embeddings_are(NoQueries)),
        ("search", embeddings_are(NoDocuments)),
        ("indexes", an_index_is(hidden=True)),
        ("indexes", an_index_is(partialFilterExpression={"kind": "fact"})),
        ("second-user", a_second_user_is_shown_what_is_not_sent),
        ("second-user", a_second_user_is_sent_what_is_not_shown),
        ("replaced", the_new_fact_is_not_sent),
        ("forgotten", a_forget_leaves(in_a_checkpoint)),
        ("forgotten", no_old_thread_is_deleted),
        ("forgotten", a_forget_leaves(in_a_fact, replaced=True)),
        ("forgotten", a_forget_leaves(in_an_event)),
        ("forgotten", a_forget_leaves(in_a_fact)),
        ("forgotten", checkpoints_cannot_be_deleted),
        ("cleanup", a_user_cannot_be_removed),
    ],
)
def test_a_broken_promise_fails_by_its_name(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    promise: str,
    breaks: Break,
) -> None:
    monkeypatch.setattr("agent_with_memory.check.SEARCH_WAIT", 3)
    memory = used(db)
    breaks(memory, monkeypatch)

    code, verdicts, printed = run(memory, capsys)

    assert [name for name, verdict in verdicts.items() if verdict == "FAIL"] == [promise], printed
    assert code == 1
    if breaks is checkpoints_cannot_be_deleted:
        assert lines(printed)["forgotten"][1] == "OperationFailure, Unauthorized", "why"
    if breaks is a_thread_has_no_key:
        assert "or another agent names its threads as a list" in lines(printed)["threads"][1]
    if breaks is the_database_refuses_the_search:
        assert lines(printed)["search"][1].startswith(REFUSED), printed
    assert "Paris" not in printed and "refused:" not in printed, "no user's words"


def test_the_older_words_are_looked_for_when_replaced_did_not_pass(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = used(db)
    the_new_fact_is_not_sent(memory, monkeypatch)
    a_forget_leaves(in_a_fact, replaced=True)(memory, monkeypatch)

    _, verdicts, printed = run(memory, capsys)

    assert (verdicts["replaced"], verdicts["forgotten"]) == ("FAIL", "FAIL"), printed


@pytest.mark.usefixtures("a_patient_check")
@pytest.mark.parametrize("fails", ["once", "for good"])
def test_one_dropped_connection_leaves_no_user_of_the_check_behind(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fails: str,
) -> None:
    memory = used(db)
    forget_user, calls = memory.forget_user, []

    def dropping(user: str) -> None:
        calls.append(user)
        if user.endswith("-a") and (fails == "for good" or len(calls) == 1):
            lost()
        forget_user(user)

    monkeypatch.setattr(memory, "forget_user", dropping)

    code, verdicts, printed = run(memory, capsys)

    [first, second] = sorted({*calls})
    assert memory.conversations(second) == [], "the other user is removed all the same"
    if fails == "once":
        assert (code, verdicts["cleanup"]) == (0, "PASS"), printed
        assert memory.conversations(first) == []
    else:
        detail = lines(printed)["cleanup"][1]
        assert code == 1 and first in detail and second not in detail, printed
        assert "more than 10 minutes later removes" in detail and "Paris" not in printed


# A delete is advised only where it can help: the index is healthy, or still answers, elsewhere.
@pytest.mark.parametrize(
    ("status", "advice"),
    [
        ("DOES_NOT_EXIST", ["memory.create_indexes() makes it"]),
        ("DELETING", ["wait until it is gone, then call memory.create_indexes()"]),
        ("FAILED", ["look at the index's definition, then delete it", "old facts are not found"]),
        ("STALE", ["It still answers", "disk space", "the log of the search process"]),
    ],
)
def test_a_line_about_a_search_index_says_what_to_do(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    advice: list[str],
) -> None:
    memory = used(db)
    a_search_index_is(status)(memory, monkeypatch)

    _, _, printed = run(memory, capsys)

    detail = lines(printed)["indexes"][1]
    assert all(part in detail for part in advice), printed
    assert ("delete it" in detail) == (status == "FAILED"), printed


@pytest.mark.parametrize(
    ("error", "verdict", "says"),
    [
        (AutoReconnect("Paris"), "UNKNOWN", "no answer in time: run the check again"),
        # A time limit of the server, which the driver raises as another error.
        (ExecutionTimeout("Paris", 50), "UNKNOWN", "no answer in time: run the check again"),
        (OperationFailure("Paris", 50), "UNKNOWN", "no answer in time: run the check again"),
        (
            OperationFailure("Paris", 13, {"codeName": "Unauthorized"}),
            "FAIL",
            "OperationFailure, Unauthorized. The user may not be allowed to search, or the index "
            "has another definition",
        ),
    ],
)
def test_an_error_of_a_search_never_advises_a_delete(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    error: PyMongoError,
    verdict: str,
    says: str,
) -> None:
    memory = used(db)

    def raises(*args: object) -> list[Document]:
        raise error

    monkeypatch.setattr(Search, "_run", raises)

    _, _, printed = run(memory, capsys)

    said, detail = lines(printed)["search"]
    assert (said, says in detail) == (verdict, True), printed
    assert "delete it" not in printed and "Paris" not in printed


def test_only_the_last_search_decides(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refused once, as while the search process restarts, and then behind, which is lag."""
    monkeypatch.setattr("agent_with_memory.check.SEARCH_WAIT", 1)
    memory = used(db)
    calls: list[object] = []

    def refused_once(*args: object) -> list[Document]:
        calls.append(args)
        if len(calls) == 1:
            raise OperationFailure("Paris", 13, {"codeName": "Unauthorized"})
        return []

    monkeypatch.setattr(Search, "_run", refused_once)

    _, _, printed = run(memory, capsys)

    verdict, detail = lines(printed)["search"]
    assert verdict == "UNKNOWN" and "OperationFailure" not in detail, printed


# The text index finds nothing, which may be lag. The vector index refuses another field.
@pytest.mark.parametrize(
    ("kind", "other", "expected"),
    [("text", "vector", "UNKNOWN"), ("vector", "text", "FAIL")],
)
def test_each_search_index_is_asked_alone(
    db: Database[Document],
    client: MongoClient[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    other: str,
    expected: str,
) -> None:
    """One index reads another field than the facts have, and the other one is right."""
    monkeypatch.setattr("agent_with_memory.check.SEARCH_WAIT", 4)
    wrong = client[f"{db.name}_wrong_{kind}"]
    client.drop_database(wrong.name)
    memory = Memory(wrong["memory"], Meanings())
    wrong.create_collection("memory")
    right = {"text": "statement", "vector": "embedding", kind: "other"}
    filters = {"kind": "token", "user": "token", "current": "boolean"}
    words = {right["text"]: {"type": "string"}, **{f: {"type": t} for f, t in filters.items()}}
    text = {"mappings": {"dynamic": False, "fields": words}}
    vectors = {"type": "vector", "path": right["vector"], "numDimensions": 3}
    meanings = [
        {**vectors, "similarity": "cosine"},
        *({"type": "filter", "path": f} for f in filters),
    ]
    wrong["memory"].create_search_index(SearchIndexModel(text, "memory_text"))
    vector = SearchIndexModel({"fields": meanings}, "memory_vector", "vectorSearch")
    wrong["memory"].create_search_index(vector)
    for keys in INDEX_KEYS:
        wrong["memory"].create_index(keys)
    wait_until(lambda: all(i["queryable"] for i in wrong["memory"].list_search_indexes()))
    try:
        _, verdicts, printed = run(memory, capsys)
    finally:
        client.drop_database(wrong.name)

    assert verdicts["indexes"] == "PASS", printed
    detail = lines(printed)["search"][1]
    assert verdicts["search"] == expected, printed
    assert f"memory_{kind}" in detail and f"memory_{other}" not in detail, printed


def test_a_silent_connection_in_the_clean_up_is_tried_once_more(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent_with_memory.check.LIMIT", 6)  # So a try has 3 seconds.
    monkeypatch.setattr("proxy.HANG_SECONDS", 60)  # Longer than the whole step may take.
    with Proxy() as proxy, MongoClient[Document](proxy.uri) as client:
        memory = Memory(client[db.name]["memory"])
        used(db)
        forget_user, calls = memory.forget_user, list[str]()

        def silent(user: str) -> None:
            if user not in calls:  # The first try of each user, so the step has to hold two.
                # A thread to delete, which `forgotten` leaves only one of the two users.
                thread = json.dumps([user, "left"]) + str(ObjectId())
                db["checkpoints"].insert_one({"thread_id": thread})
                # The threads' delete, which unlike most of a forget has no time limit of its own.
                proxy.fail(b"delete\x00\x0c\x00\x00\x00checkpoints\x00", once=True)
            calls.append(user)
            forget_user(user)

        monkeypatch.setattr(memory, "forget_user", silent)
        started = time.monotonic()

        _, verdicts, printed = run(memory, capsys)

        assert time.monotonic() - started < 40, "a try waited for as long as the connection hung"
        assert proxy.failed == 2
        assert verdicts["cleanup"] == "PASS", printed
        assert [*db["memory"].find({"user": {"$in": calls}})] == []


def test_a_clean_up_that_never_gets_an_answer_names_no_private_error(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = used(db)

    class _Private(AutoReconnect):
        pass

    def never(user: str) -> None:
        raise _Private("Paris")

    monkeypatch.setattr(memory, "forget_user", never)

    _, _, printed = run(memory, capsys)

    verdict, detail = lines(printed)["cleanup"]
    assert verdict == "FAIL" and detail.startswith("no answer in time. "), printed
    assert "_Private" not in printed and "Paris" not in printed


@pytest.mark.parametrize("stays", ["threads", "the user's document"])
def test_what_the_clean_up_leaves_is_a_fail(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stays: str,
) -> None:
    memory = used(db)

    forget_user = memory.forget_user

    def leaves(user: str) -> None:
        if stays == "threads":
            memory._collection.delete_many({"$or": [{"user": user}, {"_id": {"user": user}}]})
        else:
            forget_user(user)
            memory._collection.insert_one({"_id": {"user": user}})

    monkeypatch.setattr(memory, "forget_user", leaves)

    _, verdicts, printed = run(memory, capsys)

    assert verdicts["cleanup"] == "FAIL", printed


def test_without_mongodb_it_says_so_in_seconds_and_tries_nothing_else(
    capsys: pytest.CaptureFixture[str],
) -> None:
    nowhere = MongoClient[Document]("mongodb://127.0.0.1:1/?directConnection=true")
    started = time.monotonic()

    code, verdicts, printed = run(Memory(nowhere["app"]["memory"]), capsys)

    assert time.monotonic() - started < 10
    assert verdicts == {"mongodb": "FAIL", **dict.fromkeys(PROMISES[1:-1], "UNKNOWN")}
    assert code == 1 and "not tried" in printed
    nowhere.close()


# What it cannot know is UNKNOWN, never PASS.


@pytest.mark.usefixtures("a_patient_check")
def test_a_database_without_anything_of_the_app_is_unknown(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    code, verdicts, printed = run(Memory(db["memory"], Meanings()), capsys)

    assert verdicts == {**dict.fromkeys(PROMISES, "PASS"), "threads": "UNKNOWN"}, printed
    assert code == 3
    assert "Is this its database?" in printed


def test_threads_of_other_agents_are_counted_and_do_not_make_a_database_the_apps(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = Memory(db["memory"], Meanings())
    db["checkpoints"].insert_one({"thread_id": "session-7 of Paris"})

    _, verdicts, _ = run(memory, capsys)
    Chat(memory).say("I live in Paris.")
    _, later, printed = run(memory, capsys)

    assert verdicts["threads"] == "UNKNOWN"
    assert later["threads"] == "PASS"
    assert "out of `forget`'s reach: 1 other thread\n" in printed
    assert "session-7" not in printed


def test_what_another_check_left_does_not_make_a_database_the_apps(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = Memory(db["memory"], Meanings())
    a_killed_checks_user(memory, "0123456789ab-a", minutes=1)

    _, verdicts, printed = run(memory, capsys)

    assert verdicts["threads"] == "UNKNOWN", printed


def test_messages_without_threads_pass(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = used(db)
    db["checkpoints"].delete_many({})
    db["checkpoint_writes"].delete_many({})

    _, verdicts, printed = run(memory, capsys)

    assert verdicts["threads"] == "PASS", printed


def an_index_still_builds(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    a_search_index_is("PENDING")(memory, patch)


def no_more_time_for_unfinished_deletes(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    memory._collection.insert_one(MARKED)
    patch.setattr("agent_with_memory.check.NEW_USERS_FOR", 0)


def the_turn_times_out(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    def late(turn: Turn, *messages: object) -> None:
        raise TimeoutError("Paris took too long")

    patch.setattr(Turn, "remember", late)


def saving_a_fact_fails_once(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    set_facts, calls = Turn.set_facts, []

    def once(turn: Turn, *args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            refused()
        set_facts(turn, *args, **kwargs)

    patch.setattr(Turn, "set_facts", once)


def the_index_lags(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(memory._search, "_run", lambda *args: [])
    patch.setattr("agent_with_memory.check.SEARCH_WAIT", 1)


def the_connection_drops_twice_after_a_forget(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    clear, dropped = ThreadKeys.clear, list[str]()

    def once(keys: ThreadKeys, user: str) -> None:
        # Twice, because `forget` tries to delete the old threads once more by itself.
        if only_for_the_checks_users(user) and not keys.is_leaving(user) and len(dropped) < 2:
            dropped.append(user)
            lost()
        clear(keys, user)

    patch.setattr(ThreadKeys, "clear", once)


def checkpoints_cannot_be_reached(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    clear = ThreadKeys.clear

    def never(keys: ThreadKeys, user: str) -> None:
        if only_for_the_checks_users(user) and not keys.is_leaving(user):
            lost()
        clear(keys, user)

    patch.setattr(ThreadKeys, "clear", never)


class Compressed(JsonPlusSerializer):
    """As an app may set it up: the scan cannot read such a checkpoint."""

    def dumps_typed(self, value: Any) -> tuple[str, bytes]:
        kind, data = super().dumps_typed(value)
        return kind, zlib.compress(data)

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        return super().loads_typed((data[0], zlib.decompress(data[1])))


def the_scan_cannot_read_the_checkpoints(memory: Memory, patch: pytest.MonkeyPatch) -> None:
    saver = memory.saver

    def compressing() -> MongoDBSaver:
        own = saver()
        own.serde = Compressed()
        return own

    patch.setattr(memory, "saver", compressing)


@pytest.mark.parametrize(
    ("promise", "unsure", "why"),
    [
        ("indexes", an_index_still_builds, "not ready yet"),
        ("unfinished-deletes", no_more_time_for_unfinished_deletes, "run the check again"),
        ("recall", the_turn_times_out, "no answer in time"),
        ("recall", saving_a_fact_fails_once, "failed once"),
        ("search", the_index_lags, "memory_text did not find the fact within 0.5 seconds"),
        ("search", the_index_lags, "look at the index's definition, then delete it"),
        ("forgotten", the_scan_cannot_read_the_checkpoints, "proves nothing"),
        ("forgotten", the_connection_drops_twice_after_a_forget, "only at a second try"),
        ("forgotten", checkpoints_cannot_be_reached, "no answer in time"),
    ],
)
def test_what_it_cannot_know_is_unknown(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    promise: str,
    unsure: Break,
    why: str,
) -> None:
    memory = used(db)
    unsure(memory, monkeypatch)

    code, _, printed = run(memory, capsys)

    verdict, detail = lines(printed)[promise]
    assert (verdict, why in detail) == ("UNKNOWN", True), printed
    assert code == 3 and "FAIL" not in printed
    assert "Paris" not in printed
    if unsure is an_index_still_builds:  # The index works here, so a search would pass.
        assert lines(printed)["search"] == ("UNKNOWN", "not tried: see 'indexes'")
    if promise == "recall":  # Their passes would say nothing, without the fact that they are about.
        assert {lines(printed)[name][0] for name in ("second-user", "replaced")} == {"UNKNOWN"}


class Counted(Meanings):
    queries = 0

    def embed_query(self, text: str) -> list[float]:
        Counted.queries += 1
        return super().embed_query(text)


def test_a_program_that_is_ended_in_the_middle_of_the_check_does_not_exit_with_0(
    db: Database[Document], app: Path
) -> None:
    used(db)

    done = command(app, db.name, "myapp.memory:ready", QUIT_AT="1")

    assert done.returncode == 2 and "ended the program" in done.stderr, done.stdout + done.stderr


def test_a_signal_during_the_search_does_not_claim_to_have_waited(
    db: Database[Document],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = used(db)
    signals: list[int] = []
    monkeypatch.setattr("agent_with_memory.check.SIGNALS", signals)

    def interrupted(*args: object) -> list[Document]:
        signals.append(signal.SIGTERM)
        return []

    monkeypatch.setattr(Search, "_run", interrupted)

    _, _, printed = run(memory, capsys)

    assert lines(printed)["search"] == ("UNKNOWN", "interrupted"), printed


def test_an_embeddings_object_is_asked_only_a_few_times_by_a_search_that_waits(
    db: Database[Document], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = used(db)
    monkeypatch.setattr(memory._search, "_vectors", MadeHere(Counted()))
    monkeypatch.setattr(memory._search, "_run", lambda *args: [])
    Counted.queries = 0

    run(memory, capsys)

    # The two facts that are stored ask twice more. Without a pause it would be hundreds.
    assert 3 <= Counted.queries <= 10


# What it reads, and what it leaves behind


def test_it_finds_unfinished_deletes_without_reading_an_event_and_finishes_them(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = used(db)
    for name in ("bob", "carol"):
        chat = Chat(memory)
        chat.say("I live in Rome.", user=name)
        memory._keys.change(name, leaving=name == "bob")  # As a forget that died would leave them.

    # The usual profile holds 1 MB, and the first operations of a whole check fall out of it.
    db.create_collection("system.profile", capped=True, size=20_000_000)
    with profiled(db) as operations:
        _, _, printed = run(memory, capsys)

    assert lines(printed)["unfinished-deletes"] == ("PASS", "finished the delete of 2 users")
    assert memory.conversations("bob") == [] and memory.conversations("carol") == ["first"]
    assert places_holding(memory, "carol", "Rome") == {"memory.text", "memory.statement"}
    assert "bob" not in printed and "carol" not in printed
    [search, *_] = [
        o for o in operations if "threads_left" in str(o.get("command", {}).get("filter"))
    ]
    users = 3  # alice, bob and carol, and none of the events.
    assert (search["docsExamined"], search["nreturned"]) == (users, 2), search


def a_killed_checks_user(memory: Memory, name: str, minutes: int) -> str:
    user = f"agent-with-memory-check-{name}"
    return an_old_user(memory, user, minutes)


def an_old_user(memory: Memory, user: str, minutes: int) -> str:
    """A user whose thread key was made so many minutes ago."""
    Chat(memory).say("I have a cat.", user=user)
    made = ObjectId.from_datetime(datetime.now(UTC) - timedelta(minutes=minutes))
    memory._collection.update_one({"_id": {"user": user}}, {"$set": {"key": str(made)}})
    return user


def test_it_removes_what_a_killed_check_left_and_leaves_one_that_may_still_run(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = used(db)
    old = a_killed_checks_user(memory, "0123456789ab-a", minutes=11)
    young = a_killed_checks_user(memory, "ba9876543210-b", minutes=9)

    run(memory, capsys)

    assert memory.conversations(old) == []
    assert memory.conversations(young) == ["first"]


# Names that an app's own user may have, though they begin or end as the check's own do.
LIKE_OWN = [
    "agent-with-memory-check-",
    "agent-with-memory-check-bot",
    "agent-with-memory-check-0123456789ab-c",
    "agent-with-memory-check-0123456789AB-a",
    "agent-with-memory-check-0123456789abc-a",
    "agent-with-memory-check-0123456789ab-a\n",
    "my-agent-with-memory-check-0123456789ab-a",
]


def test_no_user_of_the_app_is_taken_for_one_of_its_own(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    memory = Memory(db["memory"], Meanings())
    for user in LIKE_OWN:
        an_old_user(memory, user, minutes=11)
    before = all_documents(db)

    _, verdicts, printed = run(memory, capsys)

    assert all_documents(db) == before
    assert verdicts["threads"] == "PASS", printed
    assert f"{len(LIKE_OWN)} threads under a thread key" in printed


@pytest.mark.parametrize("user", LIKE_OWN)
def test_a_message_of_such_a_user_makes_a_database_the_apps(
    db: Database[Document], capsys: pytest.CaptureFixture[str], user: str
) -> None:
    memory = Memory(db["memory"], Meanings())
    an_old_user(memory, user, minutes=11)
    db["checkpoints"].delete_many({})
    db["checkpoint_writes"].delete_many({})

    _, verdicts, printed = run(memory, capsys)

    assert verdicts["threads"] == "PASS", printed


def test_its_turns_are_not_traced(
    db: Database[Document], capsys: pytest.CaptureFixture[str]
) -> None:
    traced: list[object] = []

    class Recording(Client):
        def create_run(self, *args: Any, **kwargs: Any) -> None:
            traced.append(kwargs)

        def update_run(self, *args: Any, **kwargs: Any) -> None: ...

    client = Recording(api_url="http://127.0.0.1:1", api_key="none", auto_batch_tracing=False)
    memory = used(db)

    with tracing_context(enabled=True, client=client):
        Chat(memory).say("Hello")
        assert traced, "the test is blind"
        traced.clear()
        run(memory, capsys)

    assert traced == []


# The command, as an adopter runs it

APP = """
import json, logging.config, os, signal, sys

from pymongo import MongoClient, monitoring
from pymongo.errors import OperationFailure

from agent_with_memory import Memory


logging.basicConfig()  # As an app may, which would print what the package logs.


class Interrupt(monitoring.CommandListener):
    \"\"\"Signals this process at a command of the check's turns.\"\"\"

    def __init__(self):
        self.seen = 0
        self.sessions = set()

    def started(self, event):
        if lsid := event.command.get("lsid"):
            self.sessions.add(lsid["id"].hex())
        if event.command_name == "update" and event.command["update"] == "checkpoints":
            self.seen += 1
            if self.seen == int(os.environ.get("QUIT_AT", 0)):
                sys.exit()
            if self.seen == int(os.environ.get("AGAIN_AT", 0)):
                os.kill(os.getpid(), int(os.environ["AGAIN"]))
            if self.seen == int(os.environ.get("SIGNAL_AT", 0)):
                with open("sessions.json", "w") as file:
                    json.dump(sorted(self.sessions), file)
                os.kill(os.getpid(), int(os.environ["SIGNAL"]))

    def succeeded(self, event): ...

    def failed(self, event): ...


def memory():
    client = MongoClient(os.environ["APP_URI"], event_listeners=[Interrupt()])
    return Memory(client[os.environ["APP_DB"]]["memory"])


ready = memory()
nothing = None


def breaks():
    raise RuntimeError("Paris")


def refused_search():
    def refused(*args):
        said = {"codeName": "Unauthorized", "errmsg": "Paris"}
        raise OperationFailure("Paris", 13, said)

    own = memory()
    own._search._run = refused
    logging.config.dictConfig({"version": 1})  # It disables every logger that there is.
    return own


def quits():
    sys.exit()


def quits_with_0():
    sys.exit(0)


def quits_with_words():
    sys.exit("Paris")
"""


@pytest.fixture
def app(tmp_path: Path) -> Path:
    """An adopter's folder, outside the repository, with a module of their own."""
    (tmp_path / "myapp").mkdir()
    (tmp_path / "myapp" / "memory.py").write_text(APP)
    return tmp_path


def command(folder: Path, db: str, *arguments: str, **env: str) -> subprocess.CompletedProcess[str]:
    package = str(Path(agent_with_memory.__file__).parents[1])
    own = {"APP_URI": MONGODB_URI, "APP_DB": db, "PYTHONPATH": package}
    return subprocess.run(
        [sys.executable, "-m", "agent_with_memory.check", *arguments],
        cwd=folder,
        env={**os.environ, **own, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("name", ["ready", "memory"])
def test_the_command_checks_a_memory_or_what_makes_one(
    db: Database[Document], app: Path, name: str
) -> None:
    used(db)

    done = command(app, db.name, f"myapp.memory:{name}")

    verdicts = {promise: verdict for promise, (verdict, _) in lines(done.stdout).items()}
    assert verdicts == dict.fromkeys(PROMISES, "PASS"), done.stdout
    assert (done.returncode, done.stderr) == (0, "")


def test_the_apps_logging_setup_changes_no_verdict(db: Database[Document], app: Path) -> None:
    used(db)

    done = command(app, db.name, "myapp.memory:refused_search")

    verdict, detail = lines(done.stdout)["search"]
    assert verdict == "FAIL" and detail.startswith(REFUSED), done.stdout
    assert "Paris" not in done.stdout + done.stderr


def test_the_command_logs_nothing_of_the_package(
    db: Database[Document], app: Path, client: MongoClient[Document]
) -> None:
    bare = client[db.name + "_bare"]  # Without any index, which the package warns about.
    try:
        done = command(app, bare.name, "myapp.memory:ready")
    finally:
        client.drop_database(bare.name)

    assert done.returncode == 1 and done.stderr == "", done.stderr
    assert "memory.create_indexes()" in lines(done.stdout)["indexes"][1]
    assert lines(done.stdout)["search"][0] == "UNKNOWN"


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["myapp.memory"],
        ["myapp.memory:ready", "more"],
        ["myapp.nowhere:ready"],
        ["myapp.memory:missing"],
        ["myapp.memory:nothing"],
        ["myapp.memory:breaks"],
        ["myapp.memory:quits"],
        ["myapp.memory:quits_with_0"],
        ["myapp.memory:quits_with_words"],
        ["myapp.quits:memory"],
    ],
)
def test_a_command_that_is_called_wrongly_exits_with_2(app: Path, arguments: list[str]) -> None:
    (app / "myapp" / "quits.py").write_text("import sys\n\nsys.exit()\n")
    done = command(app, "unused", *arguments)

    assert (done.returncode, done.stdout) == (2, "")
    assert len(done.stderr.splitlines()) == 1, done.stderr
    if arguments == ["myapp.memory:breaks"]:
        why = 'python -c "from myapp.memory import breaks; breaks()" shows why'
        assert why in done.stderr
    assert "Paris" not in done.stderr and "Traceback" not in done.stderr


@pytest.mark.parametrize("at", [1, 4, 12])
@pytest.mark.parametrize(("interrupt", "code"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_a_check_that_is_interrupted_removes_its_users(
    db: Database[Document], app: Path, at: int, interrupt: int, code: int
) -> None:
    memory = used(db)
    before = all_documents(db)

    done = command(
        app, db.name, "myapp.memory:ready", SIGNAL=str(int(interrupt)), SIGNAL_AT=str(at)
    )

    assert done.returncode == code, done.stdout + done.stderr
    assert lines(done.stdout)["cleanup"][0] == "PASS", done.stdout
    assert "forgotten" not in lines(done.stdout), "it went on"
    if at == 1:  # In the first turn of recall, which the check ends without a second one.
        assert lines(done.stdout)["recall"] == ("UNKNOWN", "interrupted")
    assert all_documents(db) == before
    assert memory.conversations("alice") == ["first"]


@pytest.mark.parametrize("second", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("first", [signal.SIGTERM, signal.SIGINT])
def test_a_second_signal_ends_the_command_at_once(
    db: Database[Document], app: Path, first: int, second: int
) -> None:
    used(db)
    signals = {"SIGNAL": str(int(first)), "AGAIN": str(int(second))}

    done = command(app, db.name, "myapp.memory:ready", SIGNAL_AT="1", AGAIN_AT="2", **signals)

    assert done.returncode == -second, done.stdout + done.stderr
    assert "cleanup" not in lines(done.stdout)


def test_the_next_check_removes_the_users_of_one_that_was_killed(
    db: Database[Document],
    app: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = used(db)
    before = all_documents(db)
    done = command(app, db.name, "myapp.memory:ready", SIGNAL="9", SIGNAL_AT="12")
    assert done.returncode == -signal.SIGKILL
    assert all_documents(db) != before, "it left nothing, so this shows nothing"
    # MongoDB would end a transaction of the killed process after a minute. Here it does so at once.
    sessions = json.loads((app / "sessions.json").read_text())
    ids = [{"id": Binary(bytes.fromhex(one), UUID_SUBTYPE)} for one in sessions]
    db.client.admin.command("killSessions", ids)
    monkeypatch.setattr("agent_with_memory.check.LEFT_BEHIND", timedelta(0))

    run(memory, capsys)

    assert all_documents(db) == before


def test_a_user_who_may_not_list_search_indexes_gets_unknown_and_not_fail(
    db: Database[Document], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = used(db)

    def refuse() -> None:
        raise OperationFailure("not authorized to execute $listSearchIndexes", 13)

    monkeypatch.setattr(memory._collection, "list_search_indexes", refuse)

    code, verdicts, printed = run(memory, capsys)

    assert (verdicts["indexes"], verdicts["search"], code) == ("UNKNOWN", "UNKNOWN", 3), printed

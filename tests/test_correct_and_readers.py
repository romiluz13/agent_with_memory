"""A user corrects a fact, deletes a message, and sees and takes away what is stored."""

import inspect
import re
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from bson.codec_options import CodecOptions
from conftest import MONGODB_URI, Chat, Document, Meanings, extract, scripted_extractor
from langchain_core.messages import HumanMessage
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from raw_scan import places_holding
from test_forgetting import Before, slowed
from test_search import Commands

from agent_with_memory import (
    Fact,
    ForgottenError,
    Memory,
    NewFact,
    Preview,
    PreviewChangedError,
    UserMemoryMiddleware,
)


def the_fact(chat: Chat, text: str, user: str = "alice") -> Fact:
    [fact] = [fact for fact in chat.memory.current_facts(user) if fact.text == text]
    return fact


# Correct


def test_a_correction_replaces_the_wrong_fact_and_keeps_the_right_one_before_it(
    chat: Chat,
) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")

    correction = chat.memory.correct("alice", rome.id, "Lives in Parma, not Rome")

    assert chat.memory.current_facts("alice") == [correction]
    history = chat.memory.fact_history("alice", correction.id)
    assert [(fact.text, fact.current) for fact in history] == [
        ("Lives in Parma, not Rome", True),
        ("Lives in Rome", False),
        ("Lives in Paris", False),
    ]
    assert [change.replaced_by for change in history[1].changes] == [correction.id]
    assert chat.recalled() == ["Lives in Parma, not Rome"]


def test_a_correction_replaces_a_restored_fact(chat: Chat) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat, "Lives in Paris")
    chat.say("I live in Rome.")
    chat.memory.restore("alice", paris.id)

    correction = chat.memory.correct("alice", paris.id, "Lives near Paris")

    texts = [fact.text for fact in chat.memory.current_facts("alice")]
    assert texts == ["Lives near Paris", "Lives in Rome"]
    history = chat.memory.fact_history("alice", correction.id)
    assert [fact.text for fact in history] == ["Lives near Paris", "Lives in Paris"]


def test_a_correction_replaces_the_fact_whatever_the_clocks_say(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    later = {"$set": {"time": datetime.now(UTC) + timedelta(days=1)}}
    db["memory"].update_one({"_id": rome.id}, later)

    correction = chat.memory.correct("alice", rome.id, "Lives in Parma")

    assert chat.memory.current_facts("alice") == [correction]


def test_only_a_current_fact_of_the_user_can_be_corrected(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat, "Lives in Paris")
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    said, _ = chat.memory.events("alice", "first")[:2]
    assert places_holding("Rome", db) >= {"memory.text", "memory.statement"}, "the scan is blind"
    before = list(db["memory"].find({"kind": {"$ne": "user"}}))

    for user, id in [("alice", paris.id), ("bob", rome.id), ("alice", said.id), ("alice", "x")]:
        with pytest.raises(ValueError, match="no current fact"):
            chat.memory.correct(user, id, "Lives in Parma")
    for text in ("", "  "):
        with pytest.raises(ValueError, match="needs a text"):
            chat.memory.correct("alice", rome.id, text)

    assert list(db["memory"].find({"kind": {"$ne": "user"}})) == before
    assert places_holding("Parma", db) == set()


def test_a_correction_belongs_to_no_conversation_and_is_never_sent_as_a_message(
    chat: Chat,
) -> None:
    chat.say("I live in Rome.")

    def extractor(message: str, **context: Any) -> list[NewFact]:
        raise AssertionError(f"an extractor was asked about {message!r}")

    chat.use(extractor)
    correction = chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "I am in Parma")

    [event] = chat.memory.events("alice", None)
    assert (event.id, event.text) == (correction.source, "I am in Parma")
    assert (event.conversation, event.role, event.time) == (None, "user", correction.time)
    assert (event.answered_by, event.receipt, event.extraction_failed) == (None, None, False)
    assert chat.memory.events("bob", None) == []
    with pytest.raises(ValueError, match="correction"):
        UserMemoryMiddleware(chat.memory, extractor).extract("alice", event.id)
    with pytest.raises(ValueError, match="no message"):
        UserMemoryMiddleware(chat.memory, extractor).extract("bob", event.id)

    chat.use()
    for conversation in ("first", "new"):
        chat.say("Hello", conversation=conversation)
        sent = [message.text.split("</memory>")[-1] for message in chat.model.requests[-1]]
        assert "I am in Parma" in chat.model.last_request, "it is there as a fact"
        assert not any("I am in Parma" in text for text in sent), sent


def test_forgetting_a_correction_takes_the_wrong_facts_and_the_replies_that_were_sent_it(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    correction = chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "Lives in Parma")
    chat.use(replies=["Parma is nice."])
    chat.say("Where should I eat?", conversation="second")
    assert places_holding("Parma", db) >= {"memory.text", "memory.statement"}

    preview = chat.memory.preview("alice", correction.id)

    assert [fact.text for fact in preview.replaced] == ["Lives in Rome", "Lives in Paris"]
    assert correction.source in [message.id for message in preview.messages]
    sent = [one for one in preview.replies if one.reply.text == "Parma is nice."]
    assert [one.why for one in sent] == ["sent"]
    chat.memory.forget("alice", preview, keep=())
    assert places_holding("Parma", db) == set()
    assert chat.memory.current_facts("alice") == []
    assert chat.memory.events("alice", None) == []


def test_a_restore_after_a_correction_brings_the_old_fact_back_beside_it(chat: Chat) -> None:
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    chat.memory.correct("alice", rome.id, "Lives in Parma")

    chat.memory.restore("alice", rome.id)

    assert chat.recalled() == ["Lives in Rome", "Lives in Parma"]


def test_a_correction_during_a_turn_is_not_undone_by_it(chat: Chat) -> None:
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    corrected: list[Fact] = []

    def extractor(message: str, **context: Any) -> list[NewFact]:
        corrected.append(chat.memory.correct("alice", rome.id, "Lives in Parma"))
        return [NewFact("Lives in Oslo", replaces=(rome.id,))]

    chat.use(extractor)
    chat.say("I live in Oslo.")

    texts = [fact.text for fact in chat.memory.current_facts("alice")]
    assert texts == ["Lives in Oslo", "Lives in Parma"]
    [_, old] = chat.memory.fact_history("alice", corrected[0].id)
    assert [change.replaced_by for change in old.changes] == [corrected[0].id]


def test_a_message_whose_fact_was_corrected_is_not_extracted_again(chat: Chat) -> None:
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")

    def extractor(message: str, **context: Any) -> list[NewFact]:
        chat.memory.correct("alice", rome.id, "Lives in Parma")
        return [NewFact("Has a cat")]

    UserMemoryMiddleware(chat.memory, extractor).extract("alice", rome.source)

    assert [fact.text for fact in chat.memory.current_facts("alice")] == ["Lives in Parma"]


def test_a_correction_that_waits_for_a_forget_stores_nothing(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Rome.")
    chat.say("I have a cat.")
    rome, cat = the_fact(chat, "Lives in Rome"), the_fact(chat, "Has a cat")

    def forgets() -> None:
        chat.memory.forget("alice", chat.memory.preview("alice", cat.id), keep="all")

    assert places_holding("Rome", db) >= {"memory.text", "memory.statement"}, "the scan is blind"

    # The correction has read the key and begun to write, and then comes the forget.
    slow = slowed(db, Before("insert", 1, forgets))
    with pytest.raises(ForgottenError):
        slow.correct("alice", rome.id, "Lives in Parma")

    assert places_holding("Parma", db) == set()
    assert chat.memory.current_facts("alice") == [rome]


# Readers


def test_all_conversations_of_a_user_are_listed_the_last_used_first(chat: Chat) -> None:
    chat.say("I live in Rome.", conversation="first")
    chat.say("Hello", conversation="second")
    chat.fail("Are you there?", conversation="third")
    chat.say("Again", conversation="first")
    chat.say("Hello", user="bob", conversation="bobs")
    chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "Lives in Parma")

    assert chat.memory.conversations("alice") == ["first", "third", "second"]
    assert chat.memory.conversations("carol") == []


def test_all_failed_extractions_of_a_user_are_listed_the_oldest_first(chat: Chat) -> None:
    def broken(message: str, **context: Any) -> list[NewFact]:
        raise RuntimeError("the extractor is down")

    chat.say("Hello")
    chat.use(broken)
    chat.say("I live in Rome.", conversation="second")
    chat.say("I have a cat.", conversation="first")
    chat.say("I have a dog.", user="bob")

    failed = chat.memory.failed_extractions("alice")

    assert [event.text for event in failed] == ["I live in Rome.", "I have a cat."]
    for event in failed:
        UserMemoryMiddleware(chat.memory, scripted_extractor).extract("alice", event.id)
    assert chat.memory.failed_extractions("alice") == []
    assert len(chat.memory.current_facts("alice")) == 2


def in_the_request(chat: Chat) -> list[str]:
    """The facts in the last request, in their order."""
    return re.findall(r"^- \S+ \S+ UTC: (.*)$", chat.model.last_request, re.MULTILINE)


def test_a_receipt_reads_back_what_was_in_the_request_also_what_was_replaced_since(
    chat: Chat,
) -> None:
    chat.say("I live in Paris.")
    chat.say("I have a cat.")
    chat.say("Where should I eat?", conversation="second")
    sent = in_the_request(chat)
    asked, _ = chat.memory.events("alice", "second")
    paris = the_fact(chat, "Lives in Paris")
    chat.say("I live in Rome.")
    correction = chat.memory.correct("alice", the_fact(chat, "Has a cat").id, "Has two cats")

    receipt = chat.memory.recalled("alice", asked.id)

    assert sent == [one.fact.text for one in receipt if one.fact] == ["Has a cat", "Lives in Paris"]
    assert [one.seen for one in receipt] == list(asked.receipt.facts if asked.receipt else ())
    assert [(one.seen.newest, one.seen.found) for one in receipt] == [(1, None), (2, None)]
    assert receipt[1].seen.id == paris.id
    assert receipt[1].fact and not receipt[1].fact.current
    said = [event for event in chat.memory.events("alice", "first") if event.role == "user"]
    assert [one.source for one in receipt] == [said[1], said[0]]
    assert correction.id not in [one.seen.id for one in receipt]


def test_a_receipt_shows_a_gap_where_a_fact_is_gone(chat: Chat) -> None:
    chat.say("I live in Paris.")
    chat.say("I have a cat.")
    chat.say("Where should I eat?", conversation="second")
    asked, _ = chat.memory.events("alice", "second")
    before = chat.memory.recalled("alice", asked.id)

    cat = the_fact(chat, "Has a cat")
    chat.memory.forget("alice", chat.memory.preview("alice", cat.id), keep="all")

    gone, kept = chat.memory.recalled("alice", asked.id)
    assert (gone.seen, gone.fact, gone.source) == (before[0].seen, None, None)
    assert kept == before[1]


@pytest.mark.parametrize("user", [{"$ne": None}, None, ""], ids=["a condition", "none", "empty"])
def test_every_method_refuses_a_user_that_is_no_name(chat: Chat, user: Any) -> None:
    """MongoDB takes a dictionary for a condition, and this one fits every user."""
    chat.say("I live in Paris.")
    stored = chat.memory.events("alice", "first"), chat.memory.current_facts("alice")
    methods = [
        (name, list(inspect.signature(method).parameters)[2:])
        for name, method in inspect.getmembers(Memory, inspect.isfunction)
        if not name.startswith("_") and "user" in inspect.signature(method).parameters
    ]
    assert len(methods) == 14

    for name, others in methods:
        with pytest.raises(ValueError, match="non-empty string"):
            getattr(chat.memory, name)(user, *("first" for _ in others))
    with pytest.raises(ValueError, match="non-empty string"):
        UserMemoryMiddleware(chat.memory, scripted_extractor).extract(user, stored[0][0].id)

    assert stored == (chat.memory.events("alice", "first"), chat.memory.current_facts("alice"))


def test_only_the_user_reads_the_receipt_of_their_message(chat: Chat) -> None:
    chat.say("I live in Paris.")
    asked, reply = chat.memory.events("alice", "first")

    assert chat.memory.recalled("alice", asked.id) == []
    for user, id in [("bob", asked.id), ("alice", reply.id), ("alice", "x")]:
        with pytest.raises(ValueError, match="no message"):
            chat.memory.recalled(user, id)


# Delete one message


def test_a_message_that_gave_no_fact_can_be_deleted(chat: Chat, db: Database[Document]) -> None:
    """It may say again what was forgotten, and no fact leads to it."""
    chat.say("I live in Paris.")
    chat.use(replies=["Lovely.", "Yes, Paris."])
    chat.say("Paris is where I am, remember?", conversation="second")
    chat.say("Is it?", conversation="second")
    said, reply, *_ = chat.memory.events("alice", "second")
    assert places_holding("Paris is where I am", db) >= {"memory.text", "checkpoints.checkpoint"}

    preview = chat.memory.preview("alice", said.id)

    assert (preview.fact, preview.replaced, preview.others) == (None, (), ())
    assert preview.messages == (said,)
    assert [one.reply.text for one in preview.replies] == ["Lovely.", "Yes, Paris."]
    assert [one.why for one in preview.replies] == ["answers", "later"]
    assert preview.replies[0].reply == reply
    forgotten = chat.memory.forget("alice", preview, keep=())
    assert (forgotten.facts, forgotten.messages) == ((), (said.id,))
    assert places_holding("Paris is where I am", db) == set()
    assert places_holding("Yes, Paris", db) == set()
    assert the_fact(chat, "Lives in Paris"), "the fact from another message stays"
    with pytest.raises(ValueError, match="no new message"):
        chat.say(HumanMessage("Paris is where I am, remember?", id=said.id))


def test_deleting_a_message_takes_its_facts_and_brings_back_what_they_replaced(
    chat: Chat,
) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat, "Lives in Paris")
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")

    preview = chat.memory.preview("alice", rome.source)

    assert (preview.fact, preview.others) == (None, (rome,))
    assert [fact.id for fact in preview.current_again] == [paris.id]
    chat.memory.forget("alice", preview, keep="all")
    assert [(fact.id, fact.current) for fact in chat.memory.current_facts("alice")] == [
        (paris.id, True)
    ]


def test_the_preview_of_a_message_lists_a_fact_that_says_the_same_and_stays(chat: Chat) -> None:
    chat.say("I have a cat.")
    first = the_fact(chat, "Has a cat")
    chat.say("I have a cat.", conversation="second")
    [again] = [fact for fact in chat.memory.current_facts("alice") if fact.id != first.id]

    preview = chat.memory.preview("alice", first.source)

    assert (preview.others, preview.same_text) == ((first,), (again,))


def test_deleting_a_message_refuses_if_it_gives_more_facts_than_were_shown(chat: Chat) -> None:
    chat.say("Hello")
    said, _ = chat.memory.events("alice", "first")
    preview = chat.memory.preview("alice", said.id)
    extract(chat, said.id, NewFact("Says hello"))

    with pytest.raises(PreviewChangedError) as refused:
        chat.memory.forget("alice", preview, keep="all")

    assert [fact.text for fact in refused.value.preview.others] == ["Says hello"]
    chat.memory.forget("alice", refused.value.preview, keep="all")
    assert chat.memory.current_facts("alice") == []
    assert [event.role for event in chat.memory.events("alice", "first")] == ["assistant"]


@pytest.mark.parametrize("given", ["the message id", "the fact id"])
def test_the_id_of_a_correction_does_what_the_id_of_its_fact_does(chat: Chat, given: str) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    correction = chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "Lives in Parma")
    id = correction.source if given == "the message id" else correction.id

    preview = chat.memory.preview("alice", id)

    assert preview.id == id
    assert replace(preview, id=correction.id) == chat.memory.preview("alice", correction.id)
    assert [fact.text for fact in preview.replaced] == ["Lives in Rome", "Lives in Paris"]
    chat.memory.forget("alice", preview, keep="all")
    assert chat.memory.current_facts("alice") == [], "the wrong fact does not come back"


def test_only_the_users_own_message_can_be_deleted_and_the_error_tells_nothing(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Paris.")
    asked, reply = chat.memory.events("alice", "first")
    cat = chat.memory.preview("alice", asked.id)
    chat.memory.forget("alice", cat, keep=())
    chat.say("I live in Rome.")
    asked, reply = chat.memory.events("alice", "first")
    before = list(db["memory"].find({"kind": {"$ne": "user"}}))

    errors = set()
    for user, id in [
        ("bob", asked.id),
        ("bob", "x"),
        ("alice", reply.id),
        ("alice", cat.messages[0].id),
    ]:
        with pytest.raises(ValueError) as refused:
            chat.memory.preview(user, id)
        errors.add(str(refused.value).replace(user, "?").replace(id, "?"))

    assert errors == {"User '?' has no fact or message '?'."}
    assert list(db["memory"].find({"kind": {"$ne": "user"}})) == before


def test_a_field_that_a_later_version_adds_is_ignored(chat: Chat, db: Database[Document]) -> None:
    chat.say("I live in Paris.")
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    correction = chat.memory.correct("alice", rome.id, "Lives in Parma")
    chat.say("Where should I eat?", conversation="second")
    asked, _ = chat.memory.events("alice", "second")
    before = (
        chat.memory.events("alice", "second"),
        chat.memory.fact_history("alice", correction.id),
        chat.memory.recalled("alice", asked.id),
        chat.memory.preview("alice", correction.id),
    )

    new = {"added_later": True}
    memory = db["memory"]
    memory.update_many({"kind": {"$in": ["event", "fact", "user"]}}, {"$set": new})
    memory.update_many({"receipt": {"$exists": True}}, {"$set": {"receipt.added_later": True}})
    memory.update_many(
        {"receipt.facts.0": {"$exists": True}}, {"$set": {"receipt.facts.$[].added_later": True}}
    )
    memory.update_many(
        {"changes.0": {"$exists": True}}, {"$set": {"changes.$[].added_later": True}}
    )
    assert memory.count_documents({"receipt.facts.added_later": True})
    assert memory.count_documents({"changes.added_later": True})

    assert before == (
        chat.memory.events("alice", "second"),
        chat.memory.fact_history("alice", correction.id),
        chat.memory.recalled("alice", asked.id),
        chat.memory.preview("alice", correction.id),
    )
    chat.say("Where now?", conversation="second")
    assert chat.model.last_request.count("Lives in Parma") == 1


# What docs/forgetting.md says the export leaves out, apart from markers and the user's document.
NOT_EXPORTED = {
    "extraction_tries",
    "kind",
    "user",
    "embedding",
    "began",
    "answers",
    "added",
    "current_since",
    "ever_sent",
}


def readme_export(chat: Chat) -> Callable[[str], dict[str, Any]]:
    """The export function of docs/forgetting.md, on this test's Memory."""
    page = (Path(__file__).parents[1] / "docs" / "forgetting.md").read_text()
    [code] = [c for c in re.findall(r"```python\n(.*?)```", page, re.DOTALL) if "def export" in c]
    names: dict[str, Any] = {"memory": chat.memory}
    exec(code.split("exported =")[0], names)
    return names["export"]  # type: ignore[no-any-return]


def plain(value: Any) -> Any:
    """Lists for tuples, as MongoDB gives them back."""
    if isinstance(value, dict):
        return {key: plain(inner) for key, inner in value.items()}
    return [plain(inner) for inner in value] if isinstance(value, list | tuple) else value


def test_the_export_in_the_docs_holds_all_that_is_stored_about_a_user(
    chat: Chat, db: Database[Document]
) -> None:
    def broken(message: str, **context: Any) -> list[NewFact]:
        raise RuntimeError("the extractor is down")

    chat.say("I live in Paris.")
    chat.say("I have a cat.", conversation="second")
    chat.say("I have a dog.", conversation="third")
    chat.say("I live in Rome.")
    chat.memory.restore("alice", replaced(chat).id)
    chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "Lives in Parma")
    chat.memory.correct("alice", the_fact(chat, "Lives in Parma").id, "Lives in Pisa")
    dog = the_fact(chat, "Has a dog")
    chat.memory.forget("alice", chat.memory.preview("alice", dog.id), keep="all")
    chat.use(broken)
    chat.say("I have a fish.", conversation="fourth")
    chat.fail("Are you there?", conversation="fifth")
    chat.say("I live in Oslo.", user="bob")

    exported = readme_export(chat)("alice")

    stored: Collection[Document] = db["memory"].with_options(CodecOptions(tz_aware=True))
    documents = list(stored.find({"user": "alice", "kind": {"$in": ["event", "fact"]}}))
    assert {d["kind"] for d in stored.find({"user": "alice"})} == {"event", "fact", "forgotten"}
    items = {item["id"]: plain(item) for item in [*exported["events"], *exported["facts"]]}
    assert sorted(items) == sorted(document["_id"] for document in documents)
    for document in documents:
        item = items[document["_id"]]
        kept = {field: value for field, value in document.items() if field not in NOT_EXPORTED}
        kept["id"] = kept.pop("_id")
        if "statement" in kept:
            kept["text"] = kept.pop("statement")
        if receipt := kept.get("receipt"):
            # Without recall of messages a receipt stores none of these, as in 2.0.
            kept["receipt"] = {"messages": [], "message_search": "unused"} | receipt
        assert kept == {field: item[field] for field in kept}


def replaced(chat: Chat) -> Fact:
    """Alice's home before Rome."""
    rome = the_fact(chat, "Lives in Rome")
    return chat.memory.fact_history("alice", rome.id)[-1]


class SlowVectors(Meanings):
    """Takes longer for a fact than a call may wait for MongoDB."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        time.sleep(1.5)
        return super().embed_documents(texts)


def test_a_correction_gets_its_vector_however_long_that_takes(
    db: Database[Document], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user who has 20 facts or fewer is never searched for, and may have more later."""
    monkeypatch.setattr("agent_with_memory.time_limits.PATIENCE", 1)
    chat = Chat(Memory(db["memory"], SlowVectors()))
    chat.say("I live in Rome.")

    chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "Lives in Parma")

    stored = db["memory"].find_one({"statement": "Lives in Parma"})
    assert stored and stored["embedding"]


def test_the_id_of_a_correction_is_taken_for_messages(chat: Chat) -> None:
    chat.say("I live in Rome.")
    correction = chat.memory.correct("alice", the_fact(chat, "Lives in Rome").id, "Lives in Parma")

    with pytest.raises(ValueError, match="already taken"):
        chat.say(HumanMessage("Lives in Parma", id=correction.source))


# A deleted fact that another had overtaken


def paris_then_oslo(chat: Chat, how: str) -> tuple[Callable[[], Preview], Fact]:
    """Paris, then Rome, which something overtakes with Oslo. Gives what deletes the Rome fact."""
    chat.say("I live in Paris.")
    paris = the_fact(chat, "Lives in Paris")
    if how == "a chain of deleted facts":
        rome_and_cat = [NewFact("Lives in Rome", (paris.id,)), NewFact("Has a cat")]
        chat.use(lambda message, **context: rome_and_cat)
        chat.say("Rome, with a cat.")
        rome, cat = the_fact(chat, "Lives in Rome"), the_fact(chat, "Has a cat")
        more = [NewFact("Lives in Bern", (rome.id,)), NewFact("Has two cats", (cat.id,))]
        chat.use(lambda message, **context: more)
        chat.say("Bern, with two cats.")
        cats = the_fact(chat, "Has two cats")
        chat.use()
        chat.say("I live in Oslo.")
        return lambda: chat.memory.preview("alice", cats.id), paris
    if how == "a neighbour from the same message":
        chat.use(lambda message, **context: [NewFact("Lives in Rome", (paris.id,)), NewFact("Cat")])
        chat.say("Rome, with a cat.")
        chat.use()
    else:
        chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    if how == "a correction":
        chat.memory.correct("alice", rome.id, "Lives in Oslo")
    else:
        chat.say("I live in Oslo.")
    if how == "a neighbour from the same message":
        return lambda: chat.memory.preview("alice", the_fact(chat, "Cat").id), paris
    return lambda: chat.memory.preview("alice", rome.source), paris


@pytest.mark.parametrize(
    "how",
    [
        "a correction",
        "a later message",
        "a neighbour from the same message",
        "a chain of deleted facts",
    ],
)
def test_a_fact_that_was_overtaken_does_not_come_back_when_what_replaced_it_is_deleted(
    chat: Chat, how: str
) -> None:
    preview_of, paris = paris_then_oslo(chat, how)
    oslo = the_fact(chat, "Lives in Oslo")

    preview = preview_of()
    assert preview.current_again == ()
    chat.memory.forget("alice", preview, keep="all")

    assert [fact.text for fact in chat.memory.current_facts("alice")] == ["Lives in Oslo"]
    newer, older = chat.memory.fact_history("alice", oslo.id)
    assert (older.id, older.current) == (paris.id, False)
    assert [change.replaced_by for change in older.changes] == [newer.id]
    assert paris.id in [fact["id"] for fact in readme_export(chat)("alice")["facts"]]
    chat.memory.forget("alice", chat.memory.preview("alice", oslo.id), keep="all")
    assert chat.memory.current_facts("alice") == []
    assert readme_export(chat)("alice")["facts"] == []


def test_who_has_taken_a_deleted_place_is_told_by_the_last_change(chat: Chat) -> None:
    chat.say("I live in Paris.")
    paris = the_fact(chat, "Lives in Paris")
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    chat.memory.restore("alice", paris.id)
    chat.say("I live in Bern.")
    bern = the_fact(chat, "Lives in Bern")
    chat.say("I live in Oslo.")
    oslo = the_fact(chat, "Lives in Oslo")

    chat.memory.forget("alice", chat.memory.preview("alice", bern.source), keep="all")

    history = {fact.id: fact for fact in chat.memory.fact_history("alice", oslo.id)}
    assert [change.replaced_by for change in history[paris.id].changes] == [rome.id, None, oslo.id]


def test_what_a_restored_fact_had_replaced_comes_back_with_it_gone(chat: Chat) -> None:
    """Rome was brought back by the user, so nothing that stays has overtaken it."""
    chat.say("I live in Paris.")
    paris = the_fact(chat, "Lives in Paris")
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    chat.say("I live in Oslo.")
    chat.memory.restore("alice", rome.id)

    preview = chat.memory.preview("alice", rome.source)

    assert [fact.id for fact in preview.current_again] == [paris.id]


# What a refused correction leaves


@pytest.mark.parametrize("user", ["alice", "nobody"])
def test_a_refused_correction_stores_nothing_at_all(
    chat: Chat, db: Database[Document], user: str
) -> None:
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    chat.memory.forget_user("alice")
    assert db["memory"].count_documents({}) == 0

    with pytest.raises(ValueError, match="no current fact"):
        chat.memory.correct(user, rome.id, "Lives in Parma")

    assert db["memory"].count_documents({}) == 0


def test_a_stored_correction_is_returned_without_asking_mongodb_again(
    chat: Chat, db: Database[Document]
) -> None:
    """A lost connection or a `forget_user` just then would report a failure that was none."""
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")
    commands = Commands()
    with MongoClient[Document](MONGODB_URI, event_listeners=[commands]) as client:
        correction = Memory(client[db.name]["memory"]).correct("alice", rome.id, "Lives in Parma")

    names = [name for command in commands.sent for name in list(command)[:1]]
    assert [name for name in names if name != "endSessions"][-1] == "commitTransaction"
    assert chat.memory.current_facts("alice") == [correction]


def test_of_two_corrections_of_one_fact_at_once_one_is_refused(
    chat: Chat, db: Database[Document]
) -> None:
    chat.say("I live in Rome.")
    rome = the_fact(chat, "Lives in Rome")

    # The first has looked for the fact and begins to write, and then comes the second.
    other = Before("update", 1, lambda: chat.memory.correct("alice", rome.id, "Lives in Parma"))
    with pytest.raises(ValueError, match="no current fact"):
        slowed(db, other).correct("alice", rome.id, "Lives in Oslo")

    assert [fact.text for fact in chat.memory.current_facts("alice")] == ["Lives in Parma"]

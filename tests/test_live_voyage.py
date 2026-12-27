"""Automated Embedding: MongoDB has Voyage AI make the vectors, and an old fact is found by meaning.

It costs a little and needs a MongoDB that can do it, so it has addresses of its own, and never
reads `MONGODB_URI`. Atlas, or the image `mongodb/mongodb-atlas-local:preview` with a Voyage key:
`AGENT_WITH_MEMORY_ATLAS_URI=... AGENT_WITH_MEMORY_PREVIEW_URI=... uv run pytest tests/test_live_voyage.py`
The same test also runs on this repository's MongoDB, with scripted vectors in place of Voyage's.
"""  # noqa: E501

import os
import re
import time
import uuid
from collections.abc import Sequence

import pytest
from conftest import Chat, Document, Meanings
from langchain_core.embeddings import Embeddings
from pymongo import MongoClient
from pymongo.database import Database

from agent_with_memory import Fact, Memory, NewFact

FACT = "Allergic to shellfish."
QUESTION = "What should I not eat at dinner?"
NEWER = 25  # More than recall sends, so that only search can find the first one.


def found_by_meaning(
    database: Database[Document], embeddings: Embeddings | str, patience: float
) -> None:
    assert not {*_words(FACT)} & {*_words(QUESTION)}
    memory = Memory(database["memory"], embeddings)
    memory.create_indexes(timeout=patience)

    def every_line(
        message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> list[NewFact]:
        return [] if message.endswith("?") else [NewFact(line) for line in message.splitlines()]

    chat = Chat(memory)
    newer = "\n".join(f"Owns book number {n}." for n in range(NEWER))
    for told in (FACT, newer):
        chat.use(every_line)
        chat.say(told)
    deadline = time.monotonic() + patience
    while True:  # MongoDB makes the vectors after the facts are stored.
        chat.use(every_line)
        chat.say(QUESTION, conversation=uuid.uuid4().hex)
        asked = memory.events("alice", memory.conversations("alice")[0])[0]
        sent = [one.fact.text for one in memory.recalled("alice", asked.id) if one.fact]
        if FACT in sent:
            break
        assert time.monotonic() < deadline, f"not found by meaning after {patience} seconds"
        time.sleep(1)
    assert asked.receipt and asked.receipt.search == "hybrid"


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@pytest.mark.parametrize("name", ["AGENT_WITH_MEMORY_ATLAS_URI", "AGENT_WITH_MEMORY_PREVIEW_URI"])
def test_an_old_fact_is_found_by_meaning_with_automated_embedding(name: str) -> None:
    if not (uri := os.environ.get(name)):
        pytest.skip(f"not run: set {name}, it costs a little")
    with MongoClient[Document](uri) as client:
        database = client[f"agent_with_memory_live_{uuid.uuid4().hex[:12]}"]
        try:
            found_by_meaning(database, "voyage-4", patience=600)
        finally:
            client.drop_database(database)


@pytest.mark.both_rankings
def test_the_search_by_meaning_test_runs_on_scripted_vectors(
    client: MongoClient[Document], db: Database[Document]
) -> None:
    found_by_meaning(db, Meanings(), patience=60)

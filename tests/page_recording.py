"""Record the run that the landing page shows, on a real MongoDB, and write site/run.json.

One message and one reply, default settings, a scripted model. First RemoveMessage, what LangGraph's
page offers to delete messages, then this library.

    uv run python tests/page_recording.py
"""

import json
import os
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import bson
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient
from pymongo.database import Database

from agent_with_memory import Memory, NewFact, UserMemoryMiddleware
from agent_with_memory.raw_look import holding

SENTENCE = "I live in Oslo."  # The demo's first sentence.
REPLY = "Noted."  # It must not repeat the sentence, or it would be a copy too.
USER, CONVERSATION = "alice", "chat"
ROOT = Path(__file__).parent.parent

type Documents = dict[str, Any]


def record(db: Database[Documents]) -> Documents:
    """What each way leaves in this database, as the number of documents that hold the sentence."""
    return {
        "recorded": datetime.now(UTC).date().isoformat(),
        "sentence": SENTENCE,
        "versions": {
            "mongodb": db.client.server_info()["version"],
            **{name: version(name) for name in ("langchain", "langgraph")},
            "langgraph-checkpoint-mongodb": version("langgraph-checkpoint-mongodb"),
        },
        "removed": _removed(db),
        "ours": _ours(db),
    }


def _removed(db: Database[Documents]) -> Documents:
    """A checkpointer, and RemoveMessage for the message and its reply."""
    memory = _emptied(db)
    saver = MongoDBSaver(db.client, db.name)
    agent = create_agent(_model(), checkpointer=saver)
    config = memory.config(USER, CONVERSATION)  # Its thread id is how the scan finds threads.
    agent.invoke({"messages": [HumanMessage(SENTENCE)]}, config)
    before = _holding(memory)

    said = agent.get_state(config).values["messages"]
    agent.update_state(config, {"messages": [RemoveMessage(id=message.id) for message in said]})
    assert not agent.get_state(config).values["messages"], "the delete did not delete"
    after = _holding(memory)

    saver.delete_thread(config["configurable"]["thread_id"])
    return {
        "before": before,
        "after": after,
        "after_delete_thread": _holding(memory),
        "messages_after_delete_thread": len(agent.get_state(config).values.get("messages", [])),
    }


def _ours(db: Database[Documents]) -> Documents:
    """The same turn with this library, and then forget."""
    memory = _emptied(db)
    middleware = UserMemoryMiddleware(memory, lambda message, **context: [NewFact(message)])
    agent = create_agent(_model(), middleware=[middleware], checkpointer=memory.saver())
    agent.invoke({"messages": [HumanMessage(SENTENCE)]}, memory.config(USER, CONVERSATION))
    before = _holding(memory)

    fact = memory.current_facts(USER)[0]
    memory.forget(USER, memory.preview(USER, fact.id), ())  # Keeps no reply.
    return {"before": before, "after": _holding(memory)}


def _holding(memory: Memory) -> dict[str, int]:
    """How many documents of each kind hold the sentence, by the scan of the check.

    A scan of every collection must find the same documents, so that a zero is not a blind spot.
    """
    database = memory._collection.database
    found = {(place.split(".")[0], id) for place, id in holding(memory, USER, SENTENCE)}
    everywhere = {
        (name, str(document["_id"])): document
        for name in database.list_collection_names()
        if not name.startswith("system.")
        for document in database[name].find()
        if SENTENCE.encode() in bson.encode(document)
    }
    assert found == set(everywhere), "the scan of the check does not see every copy"
    names = {memory._collection.name: None, "checkpoints": "checkpoint"}
    names["checkpoint_writes"] = "checkpoint_write"
    kinds = Counter(
        names[name] or ("message" if document["kind"] == "event" else document["kind"])
        for (name, _), document in everywhere.items()
    )
    return dict(sorted(kinds.items()))


def _emptied(db: Database[Documents]) -> Memory:
    for name in ("memory", "checkpoints", "checkpoint_writes"):
        db[name].delete_many({})
    return Memory(db["memory"])


def _model() -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([REPLY]))


if __name__ == "__main__":
    uri = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true")
    with MongoClient[Documents](uri) as client:
        run = record(client["agent_with_memory_page"])
        client.drop_database("agent_with_memory_page")
    (ROOT / "site" / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))

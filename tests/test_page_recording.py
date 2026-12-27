"""What the landing page says that needs MongoDB: its recorded run, and its code."""

import json
from pathlib import Path
from typing import Any

from conftest import Chat
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.mongodb import MongoDBSaver
from page_recording import SENTENCE, record
from pymongo.database import Database
from raw_scan import places_holding
from test_page import marked

RECORDED = json.loads((Path(__file__).parent.parent / "site" / "run.json").read_text())


def test_a_new_recording_finds_the_kinds_and_counts_that_the_page_shows(
    db: Database[dict[str, Any]],
) -> None:
    again = record(db)

    assert RECORDED["sentence"] == SENTENCE
    for way in ("removed", "ours"):
        assert again[way] == RECORDED[way]


def test_the_code_of_the_page_shows_what_goes_and_forgets_it(
    chat: Chat, db: Database[dict[str, Any]]
) -> None:
    chat.say("I live in Oslo.")
    assert places_holding("Oslo", db)
    (code,) = marked("data-forget")
    shown: dict[str, Any] = {"memory": chat.memory}

    exec(code.text, shown)

    assert [message.text for message in shown["preview"].messages] == ["I live in Oslo."]
    assert not places_holding("Oslo", db)


def test_langgraph_alone_removes_a_message_by_the_steps_that_the_page_names(
    db: Database[dict[str, Any]],
) -> None:
    model = GenericFakeChatModel(messages=iter(["Noted.", "Noted."]))
    saver = MongoDBSaver(db.client, db.name)
    agent = create_agent(model, checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": "plain"}}
    agent.invoke({"messages": [HumanMessage(SENTENCE, id="gone")]}, config)
    agent.invoke({"messages": [HumanMessage("I like tea.")]}, config)
    said = agent.get_state(config).values["messages"]
    agent.update_state(
        config, {"messages": [RemoveMessage(id=said[0].id), RemoveMessage(id=said[1].id)]}
    )
    assert places_holding("Oslo", db)

    rest = agent.get_state(config).values["messages"]
    saver.delete_thread("plain")
    agent.update_state(config, {"messages": rest})

    assert not places_holding("Oslo", db)
    assert [message.text for message in agent.get_state(config).values["messages"]] == [
        "I like tea.",
        "Noted.",
    ]

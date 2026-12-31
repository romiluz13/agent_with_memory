"""`recall_messages`: what was said in the past reaches a later request, and forget removes it."""

import re

from conftest import Chat, Document, wait_for_search
from pymongo.database import Database

from agent_with_memory import Memory

SAID = "The code of my locker is 4471."
ASK = "What is the code of my locker?"


def recalling(db: Database[Document]) -> Chat:
    return Chat(Memory(db["memory"], recall_messages=True))


def told(chat: Chat, db: Database[Document], *said: str, conversation: str = "first") -> None:
    """Say these, and wait until search knows them."""
    for text in said:
        chat.say(text, conversation=conversation)
    wait_for_search(db)


def block(chat: Chat) -> str:
    """The memory block of the last request, or nothing."""
    found = re.search(r"<memory>(.*)</memory>", chat.model.last_request, re.DOTALL)
    return found[1] if found else ""


def ask(chat: Chat, text: str = ASK, conversation: str = "later", user: str = "alice") -> str:
    chat.say(text, user, conversation)
    return block(chat)


def test_a_message_of_another_conversation_reaches_the_model_in_the_next_turn(
    db: Database[Document],
) -> None:
    chat = recalling(db)
    told(chat, db, SAID)

    assert re.search(rf"^- \d{{4}}-\S+ \S+ UTC: {SAID}$", ask(chat), re.MULTILINE)

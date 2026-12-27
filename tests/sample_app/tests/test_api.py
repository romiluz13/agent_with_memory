import asyncio
import uuid
from typing import Any

from support.api import handle


def ask(*requests: dict[str, Any]) -> list[dict[str, Any]]:
    async def one_after_another() -> list[dict[str, Any]]:
        return [await handle(request) for request in requests]

    return asyncio.run(one_after_another())


def request(**fields: Any) -> dict[str, Any]:
    return {"user_id": str(uuid.uuid4()), "conversation_id": "c1", **fields}


def test_a_message_gets_a_reply() -> None:
    [answer] = ask(request(message="Where is my order?"))

    assert answer["reply"] == "Thanks, I got: Where is my order?"


def test_history_holds_what_was_said() -> None:
    user = str(uuid.uuid4())

    *_, history = ask(
        request(user_id=user, message="Hello"),
        request(user_id=user, message="Are you there?"),
        request(user_id=user, action="history"),
    )

    assert [m["text"] for m in history["messages"]] == [
        "Hello",
        "Thanks, I got: Hello",
        "Are you there?",
        "Thanks, I got: Are you there?",
    ]


def test_an_unknown_action_is_an_error() -> None:
    [answer] = ask(request(action="dance"))

    assert "dance" in answer["error"]

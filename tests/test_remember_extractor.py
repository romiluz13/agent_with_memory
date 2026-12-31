"""`RememberExtractor` saves what a user asks to have remembered, without a model."""

from collections.abc import Sequence

import pytest
from conftest import Chat

from agent_with_memory import Fact, Memory, NewFact, RememberExtractor


def test_a_turn_stores_what_the_user_asks_to_have_remembered(memory: Memory) -> None:
    chat = Chat(memory)
    chat.use(RememberExtractor())

    chat.say("Please remember that I am allergic to shellfish.")

    (fact,) = memory.current_facts("alice")
    assert fact.text == "I am allergic to shellfish."
    assert chat.recalled() == ["I am allergic to shellfish."]


def found(message: str, current_facts: Sequence[Fact] = ()) -> list[NewFact]:
    extractor = RememberExtractor()
    return list(extractor(message, previous_reply=None, current_facts=current_facts))


@pytest.mark.parametrize(
    ("message", "fact"),
    [
        ("remember that I have a dog", "I have a dog"),
        ("Remember: I have a dog", "I have a dog"),
        ("PLEASE REMEMBER THAT I have a dog", "I have a dog"),
        ("Please remember:I have a dog", "I have a dog"),
        ("Remember that  I have a dog  \nWhat should I feed it?", "I have a dog"),
    ],
)
def test_the_fact_is_the_rest_of_the_first_line(message: str, fact: str) -> None:
    assert found(message) == [NewFact(fact)]


@pytest.mark.parametrize(
    "message",
    [
        "",
        "Remember that",
        "Remember:   ",
        "Remember that\nI have a dog",
        "Remember that time in Rome?",
        "Please remember: did I lock the door? ",
        "Remember to feed the dog",
        "Remember thatched roofs",
        "Do you remember that I have a dog",
        "I have a dog. Remember that.",
        "Hello\nremember that I have a dog",
    ],
)
def test_any_other_message_gives_nothing(message: str) -> None:
    assert found(message) == []


def test_it_replaces_only_a_current_fact_with_the_same_text(memory: Memory) -> None:
    chat = Chat(memory)
    chat.use(RememberExtractor())
    chat.say("Remember that I have a dog")
    chat.say("Remember that I have a cat")
    cat, first_dog = memory.current_facts("alice")

    chat.say("Remember that I have a dog")

    dog, still_cat = memory.current_facts("alice")
    assert (dog.text, still_cat) == ("I have a dog", cat)
    assert dog.id != first_dog.id
    assert [fact.id for fact in memory.fact_history("alice", dog.id)] == [first_dog.id, dog.id]

"""The demo's model and extractor, which are rules that you can read, and what `Talker` they are.

`models.py` makes the other `Talker`, with Claude.
"""

import html
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_with_memory import Extractor, Fact, NewFact

NOTICE = (
    "Replies and what counts as a fact are scripted here. "
    "Storing, recalling, correcting and deleting are real."
)
RULE = "A message that begins with “I” or “My” is saved as one fact, unless it is a question."
# One extraction is wrong on purpose, so that there is something to correct.
WRONG, SAVED_WRONG = "At home we eat vegetarian, but I eat fish.", "I am vegetarian."
SUGGESTIONS = ["I live in Oslo.", WRONG, "What can I eat?", "I live in Bergen."]
# A person has one of each, so a new one replaces the old one.
ONE_OF = ("I live in ", "I work at ", "My name is ")


class AskedFailure(RuntimeError): ...  # It takes the same path as a real failure.


def extract(
    message: str, *, previous_reply: str | None, current_facts: Sequence[Fact], fail: bool = False
) -> list[NewFact]:
    if fail:
        raise AskedFailure
    said = " ".join(message.split())
    if said == WRONG:
        said = SAVED_WRONG
    elif said.endswith("?") or not re.match(r"(I|My)\b", said):  # \b takes "I" with any apostrophe.
        return []
    if any(fact.text == said for fact in current_facts):
        return []
    starts = tuple(start for start in ONE_OF if said.startswith(start))
    return [NewFact(said, tuple(fact.id for fact in current_facts if fact.text.startswith(starts)))]


class ScriptedModel(BaseChatModel):
    """Answers from the request that it was sent: it quotes the facts in the memory block."""

    delay: float = 0
    fail: bool = False

    @property
    def _llm_type(self) -> str:
        return "agent-with-memory-demo"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        time.sleep(self.delay)  # So that a person sees that a reply is on its way.
        if self.fail:
            raise AskedFailure
        asked = [message for message in messages if isinstance(message, HumanMessage)][-1]
        # Only the block that the middleware put first, never what the user typed.
        first = "" if isinstance(asked.content, str) else asked.content[0]
        block = str(first.get("text")) if isinstance(first, dict) else ""
        memory = block if block.startswith("<memory>\n") else ""
        facts = re.findall(r"^- \S+ \S+ UTC: (.*)$", memory, re.MULTILINE)
        quoted = " and ".join(f"“{html.unescape(fact)}”" for fact in facts)
        reply = f"Memory sent me {quoted or 'no facts about you.'}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(reply))])


def scripted(fail: str, delay: float) -> tuple[BaseChatModel, Extractor]:
    return ScriptedModel(delay=delay, fail=fail == "reply"), partial(extract, fail=fail == "save")


@dataclass(frozen=True)
class Talker:
    """Who replies and who says what a fact is, and what the page says about them."""

    models: Callable[[str, float], tuple[BaseChatModel, Extractor]]
    notice: str
    out_of_reach: str  # What forgetting cannot reach, beyond the database.
    rule: str = ""
    suggestions: Sequence[str] = ()
    wrong: str | None = None  # The sentence that is saved wrongly on purpose.
    errors: tuple[type[Exception], ...] = ()  # Of the model, to be said on the page.
    said: Callable[[BaseException], str | None] = lambda error: None
    # Why a turn ended short, and what to say without a reply and under one.
    stops: Mapping[str, tuple[str, str]] = MappingProxyType({})


SCRIPTED = Talker(
    scripted,
    NOTICE,
    "With a real model it also could not reach your traces and the model provider.",
    RULE,
    SUGGESTIONS,
    WRONG,
)

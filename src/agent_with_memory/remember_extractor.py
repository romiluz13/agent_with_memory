"""`RememberExtractor`, an `Extractor` that needs no model."""

import re
from collections.abc import Sequence

from agent_with_memory.documents import Fact, NewFact

ASKS = re.compile(r"(?:please[ \t]+)?remember(?:[ \t]+that(?!\S)|:)(.*)", re.IGNORECASE)


class RememberExtractor:
    """Takes the fact from a message that begins "remember that" or "remember:", in English."""

    def __call__(
        self, message: str, *, previous_reply: str | None, current_facts: Sequence[Fact]
    ) -> Sequence[NewFact]:
        asked = ASKS.match(message)
        fact = asked[1].strip() if asked else ""
        if not fact or fact.endswith("?"):
            return []
        return [NewFact(fact, tuple(old.id for old in current_facts if old.text == fact))]

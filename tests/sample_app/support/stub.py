from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class StubModel(BaseChatModel):
    """Answers without a provider, for local work and tests."""

    @property
    def _llm_type(self) -> str:
        return "stub"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "StubModel":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        asked = next(m for m in reversed(messages) if m.type == "human" and m.name != "context")
        reply = AIMessage(f"Thanks, I got: {asked.text}")
        return ChatResult(generations=[ChatGeneration(message=reply)])
